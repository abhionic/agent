# Abhishek Dutta, Copyright 2026, MIT License.

import os; os.environ['OMP_NUM_THREADS'] = '1' # cut RAM
os.environ['MKL_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ["KERAS_BACKEND"] = "tensorflow"
import io; import re; import subprocess
import sys; import unicodedata; import wave
from pathlib import Path

import kagglehub; import keras_hub as kh
import keras; from keras import ops
import numpy as np; import streamlit as st
from faster_whisper import WhisperModel

try:
    from piper_tts import PiperVoice, SynthesisConfig
    _PIPER_PKG = "piper_tts"
except ImportError:
    from piper import PiperVoice, SynthesisConfig
    _PIPER_PKG = "piper"

st.set_page_config(page_title="Nano Physics Voice Tutor", page_icon="⚛️", layout="centered")

class PhysicsOODGate:
    def __init__(
        self, model,
        max_unk_ratio=0.05,
        max_mean_nll=0.10,        # ~exp(0.1) = 1.1 completion perplexity
        max_mean_entropy=0.50,    # average Shannon entropy (nats) over completion
        max_routing_entropy=0.75, # entropy on first 8 tokens inside <|Think|>
        unk_token="<unk>", pad_token="<pad>",
        eos_token="<eos>", end_tag="<|End|>",
    ):
        assert model.preprocessor is not None, "Expected model.preprocessor to be attached."
        self.model = model
        self.preprocessor = model.preprocessor
        self.tokenizer = model.preprocessor.tokenizer
        self.seq_len = model.preprocessor.sequence_length

        self.max_unk_ratio = max_unk_ratio
        self.max_mean_nll = max_mean_nll
        self.max_mean_entropy = max_mean_entropy
        self.max_routing_entropy = max_routing_entropy

        self.vocab = set(self.tokenizer.get_vocabulary())

        self.unk_id = self._safe_token_to_id(unk_token)
        if self.unk_id is None:
            oov = getattr(self.tokenizer, "oov_token", None)
            self.unk_id = self._safe_token_to_id(oov) if oov else None

        self.pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if self.pad_id is None:
            self.pad_id = self._safe_token_to_id(pad_token)

        stop_ids = []
        for candidate in (
            getattr(self.tokenizer, "end_token_id", None),
            self._safe_token_to_id(eos_token),
            self._safe_token_to_id(end_tag),
        ):
            if candidate is not None and candidate not in stop_ids:
                stop_ids.append(int(candidate))
        self.stop_token_ids = tuple(stop_ids) if stop_ids else "auto"

        self.control_tags = (
            "<|User|>", "<|Model|>", "<|Think|>", "<|/Think|>",
            "<|Answer|>", "<|/Answer|>", "<|End|>")

        self.format_re = re.compile(
            r"^\s*<\|Model\|>\s*<\|Think\|>(.*?)<\|/Think\|>\s*<\|Answer\|>(.*?)<\|/Answer\|>",
            re.DOTALL)

    def _safe_token_to_id(self, token: str):
        if token and token in self.vocab:
            return int(self.tokenizer.token_to_id(token))
        return None

    def _preprocess_batch(self, text: str) -> tuple[dict, int]:
        inputs = self.preprocessor.generate_preprocess([text])
        token_ids = inputs["token_ids"]
        padding_mask = inputs["padding_mask"]

        if len(ops.shape(token_ids)) == 1:
            token_ids = ops.expand_dims(token_ids, axis=0)
            padding_mask = ops.expand_dims(padding_mask, axis=0)
            inputs = {"token_ids": token_ids, "padding_mask": padding_mask}

        active_len = int(np.sum(ops.convert_to_numpy(padding_mask[0]).astype("bool")))
        return inputs, active_len

    def _score_completion(self, prompt_len: int, scored_text: str) -> dict:
        """
        Single forward pass on prompt + generated completion to score NLL and entropy
        strictly on the unmasked tokens (<|Model|> <|Think|> ... <|/Answer|>).
        """
        full_inputs, L = self._preprocess_batch(scored_text)
        if L <= prompt_len + 2:
            return {"mean_nll": 99.0, "mean_entropy": 99.0, "routing_entropy": 99.0}

        logits = self.model(full_inputs, training=False)

        # logits[0, t] predicts token_ids[0, t + 1]
        comp_logits = logits[0, prompt_len - 1 : L - 1, :]
        targets = full_inputs["token_ids"][0, prompt_len:L]

        # Compute in NumPy so 2D indexing works identically on TensorFlow, JAX, and PyTorch
        log_probs_np = ops.convert_to_numpy(ops.log_softmax(comp_logits, axis=-1)).astype("float32")
        probs_np = np.exp(log_probs_np)
        ent_np = -np.sum(np.where(probs_np > 0, probs_np * log_probs_np, 0.0), axis=-1)

        targets_np = ops.convert_to_numpy(targets).astype("int64")
        nlls_np = -log_probs_np[np.arange(len(targets_np)), targets_np]

        # Tokens [0, 1] are <|Model|> and <|Think|>; tokens [2:10] are concept routing
        think_ent = ent_np[2 : min(10, len(ent_np))] if len(ent_np) > 2 else ent_np

        return {
            "mean_nll": float(np.mean(nlls_np)),
            "mean_entropy": float(np.mean(ent_np)),
            "routing_entropy": float(np.mean(think_ent)),}
    
    def answer_or_reject(self, user_question: str, debug: bool = False) -> dict:
        q = user_question.strip()
        if not q:
            return {"accepted": False, "reason": "empty_query", "response": None}
        if any(tag in q for tag in self.control_tags):
            return {"accepted": False, "reason": "invalid_control_tag", "response": None}

        # ASCII and ending punctuation normalization
        normalized = unicodedata.normalize("NFKD", q)
        q = normalized.encode("ascii", "ignore").decode("ascii").strip()
        if q and not (q.endswith(".") or q.endswith("?")): q = q + "?"

        # Pre-generation <unk> check
        q_ids = ops.convert_to_numpy(self.tokenizer.tokenize(q)).astype("int32").ravel()
        if self.pad_id is not None: q_ids = q_ids[q_ids != self.pad_id]
        if len(q_ids) == 0:
            return {"accepted": False, "reason": "empty_tokens", "response": None}

        unk_ratio = float(np.mean(q_ids == self.unk_id)) if self.unk_id is not None else 0.0
        if unk_ratio > self.max_unk_ratio:
            return {
                "accepted": False,
                "reason": f"oov_tokens (unk_ratio={unk_ratio:.2f})",
                "response": "I can only answer physics questions related to my training topics."}

        prompt = f"<|User|> {q} <|End|>"
        _, prompt_len = self._preprocess_batch(prompt)

        if prompt_len >= self.seq_len - 100:
            return {
                "accepted": False,
                "reason": "prompt_too_long",
                "response": "Your question is too long for my context window."}

        completion_text = self.model.generate(
            prompt, max_length=self.seq_len,
            stop_token_ids=self.stop_token_ids,
            strip_prompt=True)
        if not isinstance(completion_text, str): completion_text = str(completion_text)

        match = self.format_re.search(completion_text)
        if not match:
            return {
                "accepted": False,
                "reason": "malformed_format",
                "response": "I am not confident enough to answer this question accurately.",
                "raw": completion_text if debug else None}

        scored_text = f"{prompt} {completion_text[: match.end()].strip()}"
        scores = self._score_completion(prompt_len, scored_text)

        is_in_domain = (
            scores["mean_nll"] <= self.max_mean_nll
            and scores["mean_entropy"] <= self.max_mean_entropy
            and scores["routing_entropy"] <= self.max_routing_entropy)

        if not is_in_domain:
            return {
                "accepted": False,
                "reason": "low_confidence_ood",
                "scores": scores if debug else None,
                "response": "This question appears outside my physics knowledge base."}

        return {
            "accepted": True, "reason": "ok",
            "think": match.group(1).strip(),
            "answer": match.group(2).strip(),
            "scores": scores if debug else None}

class VoiceEngine:
    def __init__(
        self, whisper_size="base.en",
        piper_voice="en_US-kristin-medium",
        voice_dir="piper_voices",
    ):
        self.voice_dir = Path(voice_dir)
        self.voice_dir.mkdir(parents=True, exist_ok=True)

        self.stt = WhisperModel(whisper_size, device="cpu", compute_type="int8")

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
    handle = "abhionic/agent/keras/50m"
    path = kagglehub.model_download(handle)
    model = keras.saving.load_model(f"{path}/model.keras", compile=False)
    model.compile(sampler=kh.samplers.GreedySampler())

    tok = model.preprocessor.tokenizer
    tok.start_token_id = None
    tok.end_token_id = tok.token_to_id("<eos>")
    tok.pad_token_id = tok.token_to_id("<pad>")
    tok.start_of_image_token_id = None

    return PhysicsOODGate(model)

@st.cache_resource(show_spinner="Loading Whisper STT & Piper TTS...")
def load_voice_engine():
          return VoiceEngine(whisper_size="tiny.en", piper_voice="en_US-kristin-medium")

# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "mic_key" not in st.session_state:
    st.session_state.mic_key = 0
if "should_autoplay" not in st.session_state:
    st.session_state.should_autoplay = False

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
        st.session_state.should_autoplay = False
        st.rerun()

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
    sample_rate=16000,
    key=f"mic_{st.session_state.mic_key}")
text_prompt = st.chat_input("Or type a physics question...")

user_question = None
if audio_value is not None:
    with st.spinner("Transcribing voice..."):
        user_question = voice_engine.transcribe_wav_bytes(audio_value.getvalue())
    # Rotate widget key so mic resets cleanly after processing
    st.session_state.mic_key += 1
    if not user_question:
        st.warning("No speech detected. Please try recording again.")
        st.rerun()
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
            answer = res.get("answer", "").strip()
            parts = []
            if thought:
                parts.append(f"**Thought:** {thought}  ")
            if answer:
                parts.append(f"\n**Answer:** {answer}")
            full_response = "".join(parts)
            spoken_text = (
                f"{thought}. Therefore, {answer}"
                if (speak_think and thought) else answer)

    reply_audio = None
    if enable_tts and spoken_text:
        with st.spinner("Synthesizing speech..."):
            reply_audio = voice_engine.synthesize_wav_bytes(
                spoken_text, length_scale=speech_speed)
        st.session_state.should_autoplay = True

    st.session_state.messages.append(
        {"role": "assistant",
         "content": full_response,
         "audio": reply_audio,
         "scores": scores,})
    st.rerun()
