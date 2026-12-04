"""Armenian hearing: Whisper large-v3-turbo trained on Armenian, on the CPU through CTranslate2 (no torch).
Protocol (same as the PhoWhisper worker): {"ready"}, then {"path"} in -> {"partial"} per piece, then {"text"}."""
import json
import sys
import numpy as np


def main(model_dir):
    import ctranslate2
    from transformers import WhisperFeatureExtractor
    from tokenizers import Tokenizer
    from hear import pho_is_loop, pho_piece_bounds, pho_trim_loop
    model = ctranslate2.models.Whisper(model_dir, device="cpu", compute_type="int8", intra_threads=6)
    mel = WhisperFeatureExtractor.from_pretrained(model_dir)
    tok = Tokenizer.from_file(model_dir + "/tokenizer.json")
    prompt = [tok.token_to_id(t) for t in ("<|startoftranscript|>", "<|hy|>", "<|transcribe|>", "<|notimestamps|>")]
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            audio = np.fromfile(json.loads(line)["path"], dtype=np.float32)
            parts = []
            for a, b in pho_piece_bounds(audio.size, seconds=20):
                piece = audio[a:b]
                if piece.size < 1600 or float(abs(piece).max()) < 0.005:
                    continue
                feats = mel(piece, sampling_rate=16000, return_tensors="np").input_features
                r = model.generate(ctranslate2.StorageView.from_array(np.ascontiguousarray(feats)), [prompt],
                                   beam_size=3, return_no_speech_prob=True)[0]
                heard = pho_trim_loop(tok.decode(r.sequences_ids[0]).strip())
                if heard and r.no_speech_prob < 0.8 and not pho_is_loop(heard):
                    parts.append(heard)
                    print(json.dumps({"partial": heard}), flush=True)
            print(json.dumps({"text": " ".join(parts)}), flush=True)
        except Exception as e:
            print(json.dumps({"error": str(e)[:240]}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
