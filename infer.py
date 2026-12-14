# Abhishek Dutta, Copyright 2026, MIT License.

import os; import json; from pathlib import Path
import io; import re; import subprocess; import kagglehub
import sys; import unicodedata; import wave
import numpy as np; import streamlit as st
from faster_whisper import WhisperModel
from ai_edge_litert.compiled_model import CompiledModel, HardwareAccelerator

try:
    from piper_tts import PiperVoice, SynthesisConfig
    _PIPER_PKG = "piper_tts"
except ImportError:
    from piper import PiperVoice, SynthesisConfig
    _PIPER_PKG = "piper"

st.set_page_config(page_title="Nano Physics Voice Tutor", page_icon="⚛️", layout="centered")

# word piece tokenizer class
class PureWordPieceTokenizer:
    """Dependency-free WordPiece tokenizer matching keras_hub.tokenizers.WordPieceTokenizer."""

    def __init__(self, vocab_path: str | Path, config: dict):
        self.vocab = Path(vocab_path).read_text(encoding="utf-8").splitlines()
        self.token_to_id_map = {tok: i for i, tok in enumerate(self.vocab)}
        self.lowercase = config.get("lowercase", False)
        self.strip_accents = config.get("strip_accents", False)
        self.suffix = config.get("suffix_indicator", "##")
        self.unk_id = int(config["unk_id"])
        self.pad_id = int(config["pad_id"])

        specials = sorted(config.get("special_tokens", []), key=len, reverse=True)
        self.special_set = set(specials)
        self.special_re = (
            re.compile("(" + "|".join(re.escape(t) for t in specials) + ")")
            if specials else None)

    @staticmethod
    def _is_punctuation(ch: str) -> bool:
        cp = ord(ch)
        if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
            return True
        return unicodedata.category(ch).startswith("P")

    def _basic_tokenize(self, text: str) -> list[str]:
        if self.strip_accents:
            text = "".join(
                ch for ch in unicodedata.normalize("NFD", text)
                if unicodedata.category(ch) != "Mn")
        if self.lowercase: text = text.lower()

        tokens = []
        for word in text.strip().split():
            cur = []
            for ch in word:
                if self._is_punctuation(ch):
                    if cur:
                        tokens.append("".join(cur)); cur = []
                    tokens.append(ch)
                else: cur.append(ch)
            if cur: tokens.append("".join(cur))
        return tokens

    def _wordpiece_word(self, word: str, max_chars: int = 100) -> list[int]:
        if len(word) > max_chars: return [self.unk_id]
        ids = []; start = 0; n = len(word)
        while start < n:
            end = n; found = None
            while start < end:
                piece = word[start:end] if start == 0 else self.suffix + word[start:end]
                if piece in self.token_to_id_map:
                    found = self.token_to_id_map[piece]; break
                end -= 1
            if found is None: return [self.unk_id]
            ids.append(found); start = end
        return ids

    def encode(self, text: str) -> list[int]:
        ids = []
        chunks = self.special_re.split(text) if self.special_re else [text]
        for chunk in chunks:
            if not chunk: continue
            if chunk in self.special_set:
                ids.append(self.token_to_id_map[chunk])
            else:
                for word in self._basic_tokenize(chunk):
                    ids.extend(self._wordpiece_word(word))
        return ids

    def decode(self, ids: list[int]) -> str:
        toks = [self.vocab[i] for i in ids if 0 <= i < len(self.vocab) and i != self.pad_id]
        text = " ".join(toks)
        text = text.replace(f" {self.suffix}", "")
        # Tidy spacing before common punctuation
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text.strip()

# LiteRT inference gate class
class LiteRTPhysicsOODGate:
    """Drop-in replacement for PhysicsOODGate backed by LiteRT CompiledModel."""
    def __init__(
        self,
        bundle_dir: str | Path = "litert",
        max_unk_ratio=0.05,
        max_mean_nll=0.10,
        max_mean_entropy=0.50,
        max_routing_entropy=0.75,
    ):
        bundle = Path(bundle_dir)
        self.config = json.loads((bundle / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.tokenizer = PureWordPieceTokenizer(bundle / "vocab.txt", self.config)

        self.seq_len = int(self.config["seq_len"])
        self.vocab_size = int(self.config["vocab_size"])
        self.pad_id = int(self.config["pad_id"])
        self.unk_id = int(self.config["unk_id"])
        self.end_answer_id = int(self.config["end_answer_id"])
        self.stop_ids = {int(self.config["eos_id"]), int(self.config["end_tag_id"])}

        self.max_unk_ratio = max_unk_ratio
        self.max_mean_nll = max_mean_nll
        self.max_mean_entropy = max_mean_entropy
        self.max_routing_entropy = max_routing_entropy

        self.control_tags = tuple(self.config.get("special_tokens", []))
        self.format_re = re.compile(
            r"^\s*<\|Model\|>\s*<\|Think\|>(.*?)<\|/Think\|>\s*<\|Answer\|>(.*?)<\|/Answer\|>",
            re.DOTALL,)

        # Load quantized LiteRT model on CPU (XNNPACK) and preallocate I/O buffers once
        model_path = bundle / "model.tflite"
        self.model = CompiledModel.from_file(str(model_path), HardwareAccelerator.CPU)
        self.input_buffers = self.model.create_input_buffers(0)
        self.output_buffers = self.model.create_output_buffers(0)

        # Resolve input buffer order robustly from signature metadata
        sigs = self.model.get_signature_list()
        sig_inputs = next(iter(sigs.values()))["inputs"]
        self.ids_idx = next((i for i, n in enumerate(sig_inputs) if "token" in n), 0)
        self.mask_idx = next((i for i, n in enumerate(sig_inputs) if "mask" in n), 1)

    def _forward(self, token_ids: np.ndarray, padding_mask: np.ndarray) -> np.ndarray:
        self.input_buffers[self.ids_idx].write(token_ids)
        self.input_buffers[self.mask_idx].write(padding_mask)
        self.model.run_by_index(0, self.input_buffers, self.output_buffers)
        flat = self.output_buffers[0].read(self.seq_len * self.vocab_size, np.float32)
        return flat.reshape(self.seq_len, self.vocab_size)

    def answer_or_reject(self, user_question: str, debug: bool = False) -> dict:
        q = user_question.strip()
        if not q:
            return {"accepted": False, "reason": "empty_query", "response": None}
        if any(tag in q for tag in self.control_tags):
            return {"accepted": False, "reason": "invalid_control_tag", "response": None}

        # ASCII & trailing punctuation normalization
        q = unicodedata.normalize("NFKD", q).encode("ascii", "ignore").decode("ascii").strip()
        if q and not (q.endswith(".") or q.endswith("?")): q = q + "?"

        # 1. Pre-generation <unk> check
        q_ids = self.tokenizer.encode(q)
        if not q_ids:
            return {"accepted": False, "reason": "empty_tokens", "response": None}

        unk_ratio = float(np.mean([tid == self.unk_id for tid in q_ids]))
        if unk_ratio > self.max_unk_ratio:
            return {
                "accepted": False,
                "reason": f"oov_tokens (unk_ratio={unk_ratio:.2f})",
                "response": "I can only answer physics questions related to my training topics.",}

        # 2. Prepare static [1, seq_len] buffers
        prompt = f"<|User|> {q} <|End|>"
        prompt_ids = self.tokenizer.encode(prompt)
        prompt_len = len(prompt_ids)

        if prompt_len >= self.seq_len - 100:
            return {
                "accepted": False,
                "reason": "prompt_too_long",
                "response": "Your question is too long for my 128-token context window.",}

        token_ids = np.full((1, self.seq_len), self.pad_id, dtype=np.int32)
        padding_mask = np.zeros((1, self.seq_len), dtype=np.int32)
        token_ids[0, :prompt_len] = prompt_ids
        padding_mask[0, :prompt_len] = 1

        # 3. Greedy decoding + inline NLL/entropy scoring (single pass per step)
        gen_ids = []; step_nlls = []; step_entropies = []

        for pos in range(prompt_len, self.seq_len):
            logits = self._forward(token_ids, padding_mask)[pos - 1]

            shifted = logits - np.max(logits)
            log_probs = shifted - np.log(np.sum(np.exp(shifted)))
            probs = np.exp(log_probs)

            next_id = int(np.argmax(logits))
            if next_id in self.stop_ids: break

            entropy = float(-np.sum(np.where(probs > 0.0, probs * log_probs, 0.0)))
            nll = float(-log_probs[next_id])

            gen_ids.append(next_id)
            step_nlls.append(nll)
            step_entropies.append(entropy)

            token_ids[0, pos] = next_id
            padding_mask[0, pos] = 1

            # Early exit right after <|/Answer|> (saves unnecessary extra steps)
            if next_id == self.end_answer_id: break

        completion_text = self.tokenizer.decode(gen_ids)
        match = self.format_re.search(completion_text)
        if not match:
            return {
                "accepted": False,
                "reason": "malformed_format",
                "response": "I am not confident enough to answer this question accurately.",
                "raw": completion_text if debug else None,}

        # 4. Compute OOD confidence scores over <|Model|> ... <|/Answer|>
        if len(step_nlls) <= 2:
            scores = {"mean_nll": 99.0, "mean_entropy": 99.0, "routing_entropy": 99.0}
        else:
            ent_arr = np.asarray(step_entropies, dtype=np.float32)
            # Tokens [0, 1] are <|Model|> and <|Think|>; tokens [2:10] are concept routing
            think_ent = ent_arr[2 : min(10, len(ent_arr))]
            scores = {
                "mean_nll": float(np.mean(step_nlls)),
                "mean_entropy": float(np.mean(ent_arr)),
                "routing_entropy": float(np.mean(think_ent)),}

        is_in_domain = (
            scores["mean_nll"] <= self.max_mean_nll
            and scores["mean_entropy"] <= self.max_mean_entropy
            and scores["routing_entropy"] <= self.max_routing_entropy)

        if not is_in_domain:
            return {
                "accepted": False,
                "reason": "low_confidence_ood",
                "scores": scores if debug else None,
                "response": "This question appears outside my physics knowledge base.",}

        return {
            "accepted": True,
            "reason": "ok",
            "think": match.group(1).strip(),
            "answer": match.group(2).strip(),
            "scores": scores if debug else None,}

# voice engine class
class VoiceEngine:
    def __init__(
        self, whisper_size="base.en",
        piper_voice="en_US-kristin-medium",
        voice_dir="piper_voices",
    ):
        self.voice_dir = Path(voice_dir)
        self.voice_dir.mkdir(parents=True, exist_ok=True)

        self.stt = WhisperModel(whisper_size, device="cpu", compute_type="int8", 
                                cpu_threads=2, num_workers=1)

        onnx_path = self.voice_dir / f"{piper_voice}.onnx"
        json_path = self.voice_dir / f"{piper_voice}.onnx.json"
        if not (onnx_path.exists() and json_path.exists()):
            subprocess.run(
                [sys.executable, "-m", f"{_PIPER_PKG}.download_voices", piper_voice],
                cwd=str(self.voice_dir), check=True,)

        self.tts = PiperVoice.load(str(onnx_path))

    def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
        """Converts browser WAV bytes -> 16kHz mono float32 -> Whisper transcription."""
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            pcm = wf.readframes(wf.getnframes())

        # Fast in-memory path if browser already honored sample_rate=16000 mono 16-bit
        if rate == 16000 and channels == 1 and width == 2:
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        else:
            proc = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le",
                 "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "pipe:1",],
                input=wav_bytes, capture_output=True, check=True,)

            audio = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0

        segments, _ = self.stt.transcribe(
            audio, language="en",
            beam_size=5, vad_filter=True,
            initial_prompt=(
                "University physics question about force, mechanics, quantum, "
                "thermodynamics, electromagnetism, optics, and waves."))
        return " ".join(seg.text.strip() for seg in segments).strip()

    def _clean_for_speech(self, text: str) -> str:
        text = re.sub(r"[$`*]", " ", text)
        text = text.replace("^2", " squared ").replace("^3", " cubed ")
        text = text.replace("m/s^2", "meters per second squared")
        return re.sub(r"\s+", " ", text).strip()

    def synthesize_wav_bytes(self, text: str, length_scale: float = 1.0) -> bytes:
        spoken_text = self._clean_for_speech(text)
        if not spoken_text: return b""
        buf = io.BytesIO()
        syn_config = SynthesisConfig(length_scale=length_scale, sentence_silence=0.25)
        with wave.open(buf, "wb") as wf:
            self.tts.synthesize_wav(spoken_text, wf, syn_config=syn_config)
        return buf.getvalue()

@st.cache_resource(show_spinner="Loading 50M Physics Model & OOD Gate...")
def load_gate():
    try:
      os.environ["KAGGLE_USERNAME"] = st.secrets["kaggle_username"]
      os.environ["KAGGLE_KEY"] = st.secrets["kaggle_key"]
    except Exception: pass
    bundle_dir = kagglehub.model_download("abhionic/agent/tfLite/50m")
    return LiteRTPhysicsOODGate(bundle_dir)

@st.cache_resource(show_spinner="Loading Whisper STT & Piper TTS...")
def load_voice_engine():
    return VoiceEngine(whisper_size="tiny.en", piper_voice="en_US-kristin-medium")

# --- Session State ---
if "messages" not in st.session_state: st.session_state.messages = []
if "mic_key" not in st.session_state: st.session_state.mic_key = 0
if "should_autoplay" not in st.session_state: st.session_state.should_autoplay = False

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Settings")
    enable_tts = st.toggle("Speak responses (Piper TTS)", value=True)
    speak_think = st.toggle("Also read Thought aloud", value=False)
    bypass_gate = st.toggle("Bypass Gate (Echo Test Mode)", value=False)
    speech_speed = st.slider("Speech length scale", 0.75, 1.35, 1.0, 0.05)
    show_scores = st.toggle("Show OOD debug scores", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.should_autoplay = False; st.rerun()

st.title("⚛️ Nano Physics Tutor")
st.caption("Ask a university physics question by **voice** or **text**.")

# Load cached engines (skip loading Keras gate if testing audio in bypass mode)
voice_engine = load_voice_engine()
gate = None if bypass_gate else load_gate()

# Memory usage
if os.path.exists("/proc/self/status"):
  with open("/proc/self/status") as f:
    mem = {k.strip(): v.strip() for line in f if ":" in line for k, v in [line.split(":", 1)]}
  st.sidebar.caption(f"RAM now: {mem.get('VmRSS')} | Peak: {mem.get('VmHWM')}")

# --- Render Chat History ---
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("scores"):
            st.caption(
                f"Scores — NLL: `{msg['scores']['mean_nll']:.3f}`, "
                f"Entropy: `{msg['scores']['mean_entropy']:.3f}`, "
                f"Think Routing: `{msg['scores']['routing_entropy']:.3f}`")
        if msg.get("audio"):
            is_latest = idx == len(st.session_state.messages) - 1
            st.audio(
                msg["audio"], format="audio/wav",
                autoplay=(is_latest and st.session_state.should_autoplay))

# Only autoplay once right after a new assistant response is added
st.session_state.should_autoplay = False

# --- Inputs: Voice + Text ---
audio_value = st.audio_input(
    "Ask by voice (click mic to record, click stop to send)",
    sample_rate=16000, key=f"mic_{st.session_state.mic_key}")
text_prompt = st.chat_input("Or type a physics question...")

user_question = None
if audio_value is not None:
    with st.spinner("Transcribing voice..."):
        user_question = voice_engine.transcribe_wav_bytes(audio_value.getvalue())
    # Rotate widget key so mic resets cleanly after processing
    st.session_state.mic_key += 1
    if not user_question:
        st.warning("No speech detected. Please try recording again."); st.rerun()
elif text_prompt: user_question = text_prompt.strip()

# --- Inference + TTS ---
if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})

    scores = None
    if bypass_gate or gate is None:
        full_response = f"**Echo Test Mode:** I heard *{user_question}*"
        spoken_text = f"I heard: {user_question}"
    else:
        with st.spinner("Thinking..."):
            res = gate.answer_or_reject(user_question, debug=show_scores)

        scores = res.get("scores")
        if not res["accepted"]:
            msg_text = res.get("response") or "Unable to formulate response."
            full_response = f"**System Notification ({res['reason']}):** {msg_text}"
            spoken_text = msg_text
        else:
            thought = res.get("think", "").strip()
            answer = res.get("answer", "").strip(); parts = []
            if thought: parts.append(f"**Thought:** {thought}  ")
            if answer: parts.append(f"\n**Answer:** {answer}")
            full_response = "".join(parts)
            spoken_text = (
                f"{thought}. Therefore, {answer}"
                if (speak_think and thought) else answer)
    
    for m in st.session_state.messages[:-1]: m["audio"] = None
    reply_audio = None
    if enable_tts and spoken_text:
        with st.spinner("Synthesizing speech..."):
            reply_audio = voice_engine.synthesize_wav_bytes(
                spoken_text, length_scale=speech_speed)
        st.session_state.should_autoplay = True

    st.session_state.messages.append(
        {"role": "assistant", "content": full_response,
         "audio": reply_audio, "scores": scores})
    st.rerun()
