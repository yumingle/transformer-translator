import sacrebleu
from inference import translate_sentence



with open("en2cn/valid_en.txt", "r", encoding="utf-8") as f:
    src_sentences = [line.strip() for line in f.readlines()]
with open("en2cn/valid_zh.txt", "r", encoding="utf-8") as f:
    ref_sentences = [line.strip() for line in f.readlines()]

assert len(src_sentences) == len(ref_sentences), "源语言和参考翻译句子数不匹配"

hypotheses = []
for i, src in enumerate(src_sentences):
    print(f"Translating {i+1}/{len(src_sentences)}...")
    translation = translate_sentence(src)
    hypotheses.append(translation.strip())

bleu = sacrebleu.corpus_bleu(hypotheses, [ref_sentences], tokenize="zh")

print("\n========== BLEU Evaluation Result ==========")
print(f"BLEU Score: {bleu.score:.2f}")