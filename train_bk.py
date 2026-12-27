import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm

from transformer import build_transformer



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



# ---------------------#
# 1. BPE Tokenization (SentencePiece)
# ---------------------
spm.SentencePieceTrainer.Train("--input=en2cn/train_en.txt --model_prefix=en_bpe --vocab_size=16000 --model_type=bpe --character_coverage=1.0 --unk_id=0 --pad_id=1 --bos_id=2 --eos_id=3")
spm.SentencePieceTrainer.Train("--input=en2cn/train_zh.txt --model_prefix=zh_bpe --vocab_size=16000 --model_type=bpe --character_coverage=0.9995 --unk_id=0 --pad_id=1 --bos_id=2 --eos_id=3")


sp_en = spm.SentencePieceProcessor()
sp_en.load("en_bpe.model")
sp_cn = spm.SentencePieceProcessor()
sp_cn.load("zh_bpe.model")


def tokenize_en(text):
    return sp_en.encode(text, out_type=int)


def tokenize_cn(text):
    return sp_cn.encode(text, out_type=int)


UNK_ID = sp_en.unk_id()
PAD_ID = sp_en.pad_id()
BOS_ID = sp_en.bos_id()
EOS_ID = sp_en.eos_id()



# ---------------------#
# 2. Dataset & DataLoader
# ---------------------#
class TranslationDataset(Dataset):


    def __init__(self, src_file, tgt_file, src_tokenizer, tgt_tokenizer, max_len=100):
        with open(src_file, encoding="utf-8") as f:
            src_lines = [line.rstrip("\n") for line in f]
        with open(tgt_file, encoding="utf-8") as f:
            tgt_lines = [line.rstrip("\n") for line in f]

        assert len(src_lines) == len(tgt_lines)

        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.src_lines = []
        self.tgt_lines = []

        limit = max_len - 2
        total = len(src_lines)
        dropped = 0
        for i, (src_line, tgt_line) in enumerate(zip(src_lines, tgt_lines)):
            src_len = len(src_tokenizer(src_line))
            tgt_len = len(tgt_tokenizer(tgt_line))
            if src_len <= limit and tgt_len <= limit:
                self.src_lines.append(src_line)
                self.tgt_lines.append(tgt_line)
            else:
                dropped += 1
            if (i + 1) % 1_000_000 == 0:
                print(f"[filter] {i + 1}/{total}, kept={len(self.src_lines)}, dropped={dropped}")

        print(f"[filter] done: kept {len(self.src_lines)}/{total}, dropped {dropped}")


    def _encode(self, tokenizer, text):
        ids = tokenizer(text)
        return [BOS_ID] + ids + [EOS_ID]


    def __len__(self):
        return len(self.src_lines)


    def __getitem__(self, idx):
        src_ids = self._encode(self.src_tokenizer, self.src_lines[idx])
        tgt_ids = self._encode(self.tgt_tokenizer, self.tgt_lines[idx])
        return torch.LongTensor(src_ids), torch.LongTensor(tgt_ids)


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



def train(model, dataloader, optimizer, criterion, pad_idx):
    model.train()
    total_loss = 0
    step = 0
    step_loss = 0

    for src_batch, tgt_batch, src_lens, tgt_lens in dataloader:
        step += 1

        src_batch = src_batch.to(DEVICE)
        tgt_batch = tgt_batch.to(DEVICE)

        # 构建训练时 decoder 的输入和标签
        tgt_input = tgt_batch[:, :-1] # decoder的输入其实是不包含最后一个token的
        tgt_output = tgt_batch[:, 1:] # decoder的标签其实是不包含第一个token的

        src_mask, tgt_mask = create_mask(src_batch, tgt_input, pad_idx)

        # 前向传播
        optimizer.zero_grad()
        encoder_output = model.encode(src_batch, src_mask)
        decoder_output = model.decode(encoder_output, src_mask, tgt_input, tgt_mask)
        output = model.project(decoder_output)

        # 计算损失
        # 降维，(batch_size, tgt_len - 1, tgt_vocab_size) --> (batch_size * (tgt_len - 1), tgt_vocab_size)
        # 参数 -1 表示自动推断该维
        output = output.reshape(-1, output.shape[-1])
        # 降维，(batch_size, tgt_len - 1) --> (batch_size * (tgt_len - 1),)
        tgt_output = tgt_output.reshape(-1)
        loss = criterion(output, tgt_output)

        # 反向传播并更新参数
        loss.backward()
        optimizer.step()

        # 输出损失
        total_loss += loss.item()
        step_loss += loss.item()

        if step % 100 == 0:
            avg_step_loss = step_loss / 100
            print(f"Step {step}: Avg Loss = {avg_step_loss:.4f}")
            step_loss = 0

    return total_loss / len(dataloader)



def main():
    # 超参数
    SRC_VOCAB_SIZE = 16000
    TGT_VOCAB_SIZE = 16000
    SRC_SEQ_LEN = 128
    TGT_SEQ_LEN = 128
    BATCH_SIZE = 2
    NUM_EPOCHS = 10
    LR = 1e-4

    train_dataset = TranslationDataset("en2cn/train_en.txt", "en2cn/train_zh.txt", tokenize_en, tokenize_cn)
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=train_dataset.collate_fn)

    model = build_transformer(SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, SRC_SEQ_LEN, TGT_SEQ_LEN).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    for epoch in range(NUM_EPOCHS):
        loss = train(model, train_dataloader, optimizer, criterion, PAD_ID)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} - Loss: {loss:.4f}")

        torch.save(model.state_dict(), "transformer.pt")



if __name__ == "__main__":
    main()