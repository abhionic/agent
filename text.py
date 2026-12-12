# Abhishek Dutta, Copyright 2026, MIT License.

import streamlit as st; import re
import os; os.environ['KERAS_BACKEND'] = 'jax'
import numpy as np; import unicodedata
import keras; from keras import ops
import keras_hub as kh; import kagglehub
import tensorflow as tf; import time
if tf.config.list_physical_devices('GPU'):
  keras.mixed_precision.set_global_policy('mixed_float16')

class PhysicsOODGate:
    def __init__(
        self,
        model,
        max_unk_ratio=0.05,
        max_mean_nll=0.10,        # ~exp(0.1) = 1.1 completion perplexity
        max_mean_entropy=0.50,    # average Shannon entropy (nats) over completion
        max_routing_entropy=0.75, # entropy on first 8 tokens inside <|Think|>
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        end_tag="<|End|>",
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

        # Stop generation on <eos>, tokenizer.end_token_id, or <|End|>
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
            "<|Answer|>", "<|/Answer|>", "<|End|>",)

        # Regex matching your exact CoT output format
        self.format_re = re.compile(
            r"^\s*<\|Model\|>\s*<\|Think\|>(.*?)<\|/Think\|>\s*<\|Answer\|>(.*?)<\|/Answer\|>",
            re.DOTALL,)

    def _safe_token_to_id(self, token: str):
        if token and token in self.vocab:
            return int(self.tokenizer.token_to_id(token))
        return None

    def _preprocess_batch(self, text: str) -> tuple[dict, int]:
        """Runs preprocessor.generate_preprocess([text]) and returns (inputs_dict, active_len)."""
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
        Single forward pass to compute NLL and predictive entropy
        strictly on the unmasked generated tokens.
        """
        full_inputs, L = self._preprocess_batch(scored_text)
        if L <= prompt_len + 2:
            return {"mean_nll": 99.0, "mean_entropy": 99.0, "routing_entropy": 99.0}

        logits = self.model(full_inputs, training=False)

        # logits[0, t] predicts token_ids[0, t + 1]
        comp_logits = logits[0, prompt_len - 1 : L - 1, :]
        targets = full_inputs["token_ids"][0, prompt_len:L]

        log_probs = ops.log_softmax(comp_logits, axis=-1)
        probs = ops.exp(log_probs)

        # Entropy per generated step: H = -sum(p * log p)
        entropies = -ops.sum(probs * log_probs, axis=-1)

        # NLL of each generated token: -log p(target)
        idx = ops.arange(L - prompt_len, dtype="int32")
        target_tensor = ops.cast(targets, "int32")
        nlls = -log_probs[idx, target_tensor]

        nlls_np = ops.convert_to_numpy(nlls)
        ent_np = ops.convert_to_numpy(entropies)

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

        # 0. Apply ASCII and ending punctuation normalization
        normalized = unicodedata.normalize('NFKD', q)
        ascii_text = normalized.encode('ascii', 'ignore').decode('ascii')
        q = ascii_text.strip()
        if q and not (q.endswith('.') or q.endswith('?')):
            q = q + '?'

        # 1. Pre-generation <unk> check on user query
        q_ids = ops.convert_to_numpy(self.tokenizer.tokenize(q)).astype("int32").ravel()
        if self.pad_id is not None:
            q_ids = q_ids[q_ids != self.pad_id]
        if len(q_ids) == 0:
            return {"accepted": False, "reason": "empty_tokens", "response": None}

        unk_ratio = float(np.mean(q_ids == self.unk_id)) if self.unk_id is not None else 0.0
        if unk_ratio > self.max_unk_ratio:
            return {
                "accepted": False,
                "reason": f"oov_tokens (unk_ratio={unk_ratio:.2f})",
                "response": "I can only answer physics questions related to my training topics.",}

        # 2. Generate response and assert format
        prompt = f"<|User|> {q} <|End|>"
        _, prompt_len = self._preprocess_batch(prompt)

        if prompt_len >= self.seq_len - 100:
            return {
                "accepted": False,
                "reason": "prompt_too_long",
                "response": "Your question is too long for my 128-token context window.",}

        completion_text = self.model.generate(
            prompt,
            max_length=self.seq_len,
            stop_token_ids=self.stop_token_ids,
            strip_prompt=True,
        )
        if not isinstance(completion_text, str):
            completion_text = str(completion_text)

        match = self.format_re.search(completion_text)
        if not match:
            return {
                "accepted": False,
                "reason": "malformed_format",
                "response": "I am not confident enough to answer this question accurately.",
                "raw": completion_text if debug else None,
            }

        # 3. Score completion confidence via a single forward pass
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
                "response": "This question appears outside my physics knowledge base.",}

        return {
            "accepted": True,
            "reason": "ok",
            "think": match.group(1).strip(),
            "answer": match.group(2).strip(),
            "scores": scores if debug else None,}

st.title('Nano Foundation Model')
os.environ['KAGGLE_USERNAME'] = st.secrets['kaggle_username']
os.environ['KAGGLE_KEY'] = st.secrets['kaggle_key']

# load the model once and use it across all users and sessions
@st.cache_resource
def load_model(): return kagglehub.model_download('abhionic/agent/keras/50m')

path = load_model()
model = keras.saving.load_model(f'{path}/model.keras', compile=False)
sampler = kh.samplers.GreedySampler() #TopPSampler(temperature=1.0, p=0.1, k=5)
model.compile(sampler=sampler); tok = model.preprocessor.tokenizer
# architecture patching
tok.start_token_id = None; tok.end_token_id = tok.token_to_id('<eos>')
tok.pad_token_id = tok.token_to_id('<pad>'); tok.start_of_image_token_id = None

# Instantiate Physics OOD Gate
gate = PhysicsOODGate(model)

# initialize chat history
if 'messages' not in st.session_state: st.session_state.messages = []

# stream assistant response in chat message container
def stream(outext):
    def stream_data():
        for word in outext.split(' '): yield word + ' '; time.sleep(0.02)
    with st.chat_message('assistant'): st.write_stream(stream_data)

# display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message['role']): st.markdown(message['content'])

def generate_response(question):
    res = gate.answer_or_reject(question, debug=False)

    full_response = ""
    if not res["accepted"]:
        full_response = f"**System Notification:** {res.get('response', 'Unable to formulate response.')}"
    else:
        thought = res.get("think", "").strip()
        answer = res.get("answer", "").strip()

        parts = []
        if thought:
            parts.append(f"**Thought:** {thought}  ")
        if answer:
            parts.append(f"\n**Answer:** {answer}")
        full_response = "".join(parts)

    stream(full_response)
    return full_response

# react to user input
if prompt := st.chat_input('please ask direct physics question'):
    # add user message to chat history
    st.session_state.messages.append({'role': 'user', 'content': prompt})
    # display user message in chat message container
    with st.chat_message('user'): st.markdown(prompt)
    full_response = generate_response(prompt)
    # add assistant response to chat history
    st.session_state.messages.append({'role': 'assistant', 'content': full_response})
