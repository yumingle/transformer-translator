import os
import hashlib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm
import numpy as np

from transformer import build_transformer


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------#
# 1. BPE Tokenization (SentencePiece)
# ---------------------
# 下面这几个特殊 token 的 id 是和 SentencePiece 训练命令里的
# --unk_id=0 --pad_id=1 --bos_id=2 --eos_id=3 写死对应的。
UNK_ID, PAD_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

# 分词器放在模块级全局变量里，供 tokenize_en/tokenize_cn 使用。
# 它们只在主进程里由 setup_tokenizers() 赋值。Ubuntu 下 DataLoader 默认用 fork，
# worker 直接继承主进程内存、不会重新 import 本模块；即便改 spawn，worker 也只会
# 切缓存、不再分词，用不到这两个全局变量，所以两种平台都安全。
_SP_EN = None
_SP_CN = None


def tokenize_en(text):
    return _SP_EN.encode(text, out_type=int)


def tokenize_cn(text):
    return _SP_CN.encode(text, out_type=int)


def setup_tokenizers():
    """训练 BPE 并加载中英文分词器。只在主进程调用一次。

    Ubuntu 默认用 fork 启 worker，worker 继承主进程内存，不会重新 import 本模块；
    但若把 start method 改成 spawn（例如排查 CUDA+fork 卡死问题时），每个 worker 都会
    重新 import 本模块——BPE 训练若写在模块顶层就会被重复执行、甚至并发写坏 .model 文件。
    所以统一放到这里、只在主进程跑一次，两种平台都安全。
    """
    global _SP_EN, _SP_CN
    spm.SentencePieceTrainer.Train("--input=en2cn/train_en.txt --model_prefix=en_bpe --vocab_size=16000 --model_type=bpe --character_coverage=1.0 --unk_id=0 --pad_id=1 --bos_id=2 --eos_id=3")
    spm.SentencePieceTrainer.Train("--input=en2cn/train_zh.txt --model_prefix=zh_bpe --vocab_size=16000 --model_type=bpe --character_coverage=0.9995 --unk_id=0 --pad_id=1 --bos_id=2 --eos_id=3")

    _SP_EN = spm.SentencePieceProcessor()
    _SP_EN.load("en_bpe.model")
    _SP_CN = spm.SentencePieceProcessor()
    _SP_CN.load("zh_bpe.model")



# ---------------------#
# 2. Dataset & DataLoader
# ---------------------#
class TranslationDataset(Dataset):
    """读入平行语料，按 max_len 过滤，并把 BPE 编码结果缓存到磁盘。

    缓存格式：src/tgt 各存成一个扁平 int32 数组（所有句子的 token id 拼在一起），
    再加一个 int64 的 offsets 数组标记每句起止位置。用 numpy 内存映射（memmap）读取：
    首次构建后，每个 epoch 不再重复分词。多个 worker 只是映射同一份文件（fork 下继承
    内存映射、spawn 下共享 OS 页缓存），不会各自把几 GB 数据复制进内存。
    """

    def __init__(self, src_file, tgt_file, src_tokenizer, tgt_tokenizer, max_len=100, cache_dir="cache"):
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_len = max_len
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        # 用「源/目标文件 + 分词器模型 + max_len」生成缓存签名；任一变，缓存自动重建
        base = hashlib.md5(self._signature(src_file, tgt_file).encode("utf-8")).hexdigest()[:12]
        self.src_cache = os.path.join(cache_dir, f"{base}.src.npy")
        self.tgt_cache = os.path.join(cache_dir, f"{base}.tgt.npy")
        self.src_off_cache = os.path.join(cache_dir, f"{base}.src_off.npy")
        self.tgt_off_cache = os.path.join(cache_dir, f"{base}.tgt_off.npy")

        if self._cache_exists():
            print(f"[cache] 命中缓存，直接加载: {self.src_cache}")
            self._load_cache()
        else:
            print(f"[cache] 未命中缓存，开始构建: {self.src_cache}")
            self._build_and_save_cache(src_file, tgt_file)


    def _signature(self, src_file, tgt_file):
        parts = []
        for p in (src_file, tgt_file, "en_bpe.model", "zh_bpe.model"):
            try:
                st = os.stat(p)
                parts.append(f"{p}:{st.st_size}:{st.st_mtime_ns}")
            except OSError:
                parts.append(f"{p}:missing")
        parts.append(f"max_len={self.max_len}")
        return "|".join(parts)


    def _cache_exists(self):
        return all(os.path.exists(p) for p in
                   (self.src_cache, self.tgt_cache, self.src_off_cache, self.tgt_off_cache))


    def _encode(self, tokenizer, text):
        ids = tokenizer(text)
        return [BOS_ID] + ids + [EOS_ID]


    def _build_and_save_cache(self, src_file, tgt_file):
        # 逐行读取，避免一次性把 1000 万行字符串全部放进内存
        src_seqs, tgt_seqs = [], []
        src_off, tgt_off = [0], [0]
        dropped = 0
        total = 0

        with open(src_file, encoding="utf-8") as fs, open(tgt_file, encoding="utf-8") as ft:
            for i, (src_line, tgt_line) in enumerate(zip(fs, ft)):
                src_line = src_line.rstrip("\n")
                tgt_line = tgt_line.rstrip("\n")
                total = i + 1

                # 含 BOS/EOS 后的长度 <= max_len（等价于原来的 raw_len <= max_len-2）
                s = self._encode(self.src_tokenizer, src_line)
                t = self._encode(self.tgt_tokenizer, tgt_line)
                if len(s) <= self.max_len and len(t) <= self.max_len:
                    src_seqs.append(np.asarray(s, dtype=np.int32))
                    tgt_seqs.append(np.asarray(t, dtype=np.int32))
                    src_off.append(src_off[-1] + len(s))
                    tgt_off.append(tgt_off[-1] + len(t))
                else:
                    dropped += 1

                if (i + 1) % 1_000_000 == 0:
                    print(f"[filter] {i + 1}/{total}, kept={len(src_seqs)}, dropped={dropped}")

            # 校验中英文行数一致
            if fs.readline() or ft.readline():
                raise ValueError(f"源/目标文件行数不一致: {src_file} vs {tgt_file}")

        src_data = np.concatenate(src_seqs).astype(np.int32) if src_seqs else np.zeros(0, dtype=np.int32)
        tgt_data = np.concatenate(tgt_seqs).astype(np.int32) if tgt_seqs else np.zeros(0, dtype=np.int32)
        np.save(self.src_cache, src_data)
        np.save(self.tgt_cache, tgt_data)
        np.save(self.src_off_cache, np.asarray(src_off, dtype=np.int64))
        np.save(self.tgt_off_cache, np.asarray(tgt_off, dtype=np.int64))

        print(f"[filter] done: kept {len(src_off) - 1}/{total}, dropped {dropped}")
        del src_seqs, tgt_seqs, src_data, tgt_data
        self._load_cache()


    def _load_cache(self):
        self.src_data = np.load(self.src_cache, mmap_mode="r")
        self.tgt_data = np.load(self.tgt_cache, mmap_mode="r")
        self.src_offsets = np.load(self.src_off_cache, mmap_mode="r")
        self.tgt_offsets = np.load(self.tgt_off_cache, mmap_mode="r")
        self._n = int(len(self.src_offsets) - 1)


    def __len__(self):
        return self._n


    def __getitem__(self, idx):
        s0, s1 = int(self.src_offsets[idx]), int(self.src_offsets[idx + 1])
        t0, t1 = int(self.tgt_offsets[idx]), int(self.tgt_offsets[idx + 1])
        src_ids = torch.from_numpy(self.src_data[s0:s1].astype(np.int64))
        tgt_ids = torch.from_numpy(self.tgt_data[t0:t1].astype(np.int64))
        return src_ids, tgt_ids


    @staticmethod
    def collate_fn(batch):
        """对一个batch的输入和输出token序列，依照最长的序列长度，用<pad> token进行填充"""

        src_batch, tgt_batch = zip(*batch)
        src_lens = [len(x) for x in src_batch]
        tgt_lens = [len(x) for x in tgt_batch]
        src_batch = nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=PAD_ID)
        tgt_batch = nn.utils.rnn.pad_sequence(tgt_batch, batch_first=True, padding_value=PAD_ID)

        return src_batch, tgt_batch, src_lens, tgt_lens



# ---------------------#
# 3. mask
# ---------------------#
def create_mask(src_batch, tgt_batch, pad_idx):
    # mask <pad> token for encoder
    # (batch_size, src_len) ----> (batch_size, 1, 1, src_len)
    src_mask = (src_batch != pad_idx).unsqueeze(1).unsqueeze(2)

    # mask <pad> token for decoder
    # (batch_size, tgt_len) ----> (batch_size, 1, 1, tgt_len)
    tgt_pad_mask = (tgt_batch != pad_idx).unsqueeze(1).unsqueeze(2)
    tgt_len = tgt_batch.size(1)
    # causal mask of decoder
    tgt_causal_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=tgt_batch.device)).bool()
    # <pad> token mask 叠加 causal mask
    tgt_mask = tgt_pad_mask & tgt_causal_mask # (batch_size, 1, tgt_len, tgt_len)

    return src_mask, tgt_mask



def train(model, dataloader, optimizer, criterion, pad_idx, scaler=None, grad_accum_steps=1):
    """训练一个 epoch。

    - scaler: torch.amp.GradScaler。传入则启用混合精度(AMP)；传 None 则纯 fp32。
    - grad_accum_steps: 梯度累积步数，等效 batch = dataloader.batch_size * grad_accum_steps。
    """
    model.train()
    total_loss = 0.0
    step = 0
    step_loss = 0.0
    accum = 0

    optimizer.zero_grad(set_to_none=True)

    for src_batch, tgt_batch, src_lens, tgt_lens in dataloader:
        step += 1

        src_batch = src_batch.to(DEVICE, non_blocking=True)
        tgt_batch = tgt_batch.to(DEVICE, non_blocking=True)

        # 构建训练时 decoder 的输入和标签
        tgt_input = tgt_batch[:, :-1] # decoder的输入其实是不包含最后一个token的
        tgt_output = tgt_batch[:, 1:] # decoder的标签其实是不包含第一个token的

        src_mask, tgt_mask = create_mask(src_batch, tgt_input, pad_idx)

        # 前向传播（AMP 下 attention/linear 等自动用 fp16，layer norm/softmax 保持 fp32）
        with torch.amp.autocast(DEVICE.type, enabled=(scaler is not None)):
            encoder_output = model.encode(src_batch, src_mask)
            decoder_output = model.decode(encoder_output, src_mask, tgt_input, tgt_mask)
            output = model.project(decoder_output)

        # 计算损失（projection 输出在 AMP 下是 fp16，这里转回 fp32 让 CrossEntropy 更稳）
        output = output.float().reshape(-1, output.shape[-1])
        tgt_output = tgt_output.reshape(-1)
        loss = criterion(output, tgt_output)
        loss = loss / grad_accum_steps # 梯度累积：把 loss 均摊到每个 micro-batch

        # 反向传播并更新参数
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        accum += 1
        if accum % grad_accum_steps == 0:
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        # 输出损失（* grad_accum_steps 还原成真实 loss 用于日志）
        total_loss += loss.item() * grad_accum_steps
        step_loss += loss.item() * grad_accum_steps

        if step % 100 == 0:
            avg_step_loss = step_loss / 100
            print(f"Step {step}: Avg Loss = {avg_step_loss:.4f}")
            step_loss = 0.0

    # epoch 末尾不足一个累积窗口的残留梯度会被丢弃（<= grad_accum_steps-1 个 micro-batch），
    # 对千万级样本可以忽略不计；下一次调用 train() 开头会 zero_grad 清掉。

    return total_loss / len(dataloader)



def main():
    # --------------------- 超参数 ---------------------
    SRC_VOCAB_SIZE = 16000
    TGT_VOCAB_SIZE = 16000
    SRC_SEQ_LEN = 128
    TGT_SEQ_LEN = 128
    BATCH_SIZE = 128            # micro-batch 大小（需能放进显存，3090 上 128 比较稳）
    GRAD_ACCUM_STEPS = 4        # 梯度累积步数，等效 batch = 128 * 4 = 512
    NUM_EPOCHS = 3
    LR = 1e-4                   # 等效 batch 变大后建议配合 warmup 适当调大
    NUM_WORKERS = 8             # 数据加载子进程数（Ubuntu fork 下开销低，8 通常够用，别超过 CPU 核数）

    # 只在主进程训练/加载分词器
    setup_tokenizers()

    train_dataset = TranslationDataset("en2cn/train_en.txt", "en2cn/train_zh.txt",
                                       tokenize_en, tokenize_cn, cache_dir="cache")
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=BATCH_SIZE,
                                  shuffle=True,
                                  collate_fn=train_dataset.collate_fn,
                                  num_workers=NUM_WORKERS,
                                  pin_memory=True,
                                  drop_last=True,                          # 丢弃不足一个 batch 的尾部
                                  persistent_workers=(NUM_WORKERS > 0))    # 跨 epoch 复用 worker

    model = build_transformer(SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, SRC_SEQ_LEN, TGT_SEQ_LEN).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    # AMP 混合精度：3090 的 Tensor Core 需要 fp16 才能发挥性能
    scaler = torch.amp.GradScaler("cuda", enabled=True) if DEVICE.type == "cuda" else None

    for epoch in range(NUM_EPOCHS):
        loss = train(model, train_dataloader, optimizer, criterion, PAD_ID,
                     scaler=scaler, grad_accum_steps=GRAD_ACCUM_STEPS)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} - Loss: {loss:.4f}")

        torch.save(model.state_dict(), "transformer.pt")



if __name__ == "__main__":
    main()
