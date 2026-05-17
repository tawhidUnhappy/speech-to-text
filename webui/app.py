"""
Gradio web UI for the speech-to-text API.
All requests go to the API server via HTTP — this file contains no Whisper logic.
"""

import json
import uuid
from pathlib import Path

import gradio as gr
import requests

from app.config import TEMP_DIR

LANGUAGES = [
    "Auto-detect",
    "Afrikaans", "Albanian", "Amharic", "Arabic", "Armenian", "Assamese",
    "Azerbaijani", "Bashkir", "Basque", "Belarusian", "Bengali", "Bosnian",
    "Breton", "Bulgarian", "Burmese", "Castilian", "Catalan", "Chinese",
    "Croatian", "Czech", "Danish", "Dutch", "English", "Estonian", "Faroese",
    "Finnish", "Flemish", "French", "Galician", "Georgian", "German", "Greek",
    "Gujarati", "Haitian Creole", "Hausa", "Hawaiian", "Hebrew", "Hindi",
    "Hungarian", "Icelandic", "Indonesian", "Italian", "Japanese", "Javanese",
    "Kannada", "Kazakh", "Khmer", "Korean", "Lao", "Latin", "Latvian",
    "Letzeburgesch", "Lingala", "Lithuanian", "Luxembourgish", "Macedonian",
    "Malagasy", "Malay", "Malayalam", "Maltese", "Maori", "Marathi",
    "Moldavian", "Moldovan", "Mongolian", "Myanmar", "Nepali", "Norwegian",
    "Nynorsk", "Occitan", "Panjabi", "Pashto", "Persian", "Polish",
    "Portuguese", "Punjabi", "Pushto", "Romanian", "Russian", "Sanskrit",
    "Serbian", "Shona", "Sindhi", "Sinhala", "Slovak", "Slovenian",
    "Somali", "Spanish", "Sundanese", "Swahili", "Swedish", "Tagalog",
    "Tajik", "Tamil", "Tatar", "Telugu", "Thai", "Tibetan", "Turkish",
    "Turkmen", "Ukrainian", "Urdu", "Uzbek", "Valencian", "Vietnamese",
    "Welsh", "Yiddish", "Yoruba",
]

LANGUAGE_CODES: dict[str, str | None] = {
    "Auto-detect": None,
    "Afrikaans": "af", "Albanian": "sq", "Amharic": "am", "Arabic": "ar",
    "Armenian": "hy", "Assamese": "as", "Azerbaijani": "az", "Bashkir": "ba",
    "Basque": "eu", "Belarusian": "be", "Bengali": "bn", "Bosnian": "bs",
    "Breton": "br", "Bulgarian": "bg", "Burmese": "my", "Castilian": "es",
    "Catalan": "ca", "Chinese": "zh", "Croatian": "hr", "Czech": "cs",
    "Danish": "da", "Dutch": "nl", "English": "en", "Estonian": "et",
    "Faroese": "fo", "Finnish": "fi", "Flemish": "nl", "French": "fr",
    "Galician": "gl", "Georgian": "ka", "German": "de", "Greek": "el",
    "Gujarati": "gu", "Haitian Creole": "ht", "Hausa": "ha", "Hawaiian": "haw",
    "Hebrew": "he", "Hindi": "hi", "Hungarian": "hu", "Icelandic": "is",
    "Indonesian": "id", "Italian": "it", "Japanese": "ja", "Javanese": "jw",
    "Kannada": "kn", "Kazakh": "kk", "Khmer": "km", "Korean": "ko",
    "Lao": "lo", "Latin": "la", "Latvian": "lv", "Letzeburgesch": "lb",
    "Lingala": "ln", "Lithuanian": "lt", "Luxembourgish": "lb",
    "Macedonian": "mk", "Malagasy": "mg", "Malay": "ms", "Malayalam": "ml",
    "Maltese": "mt", "Maori": "mi", "Marathi": "mr", "Moldavian": "ro",
    "Moldovan": "ro", "Mongolian": "mn", "Myanmar": "my", "Nepali": "ne",
    "Norwegian": "no", "Nynorsk": "nn", "Occitan": "oc", "Panjabi": "pa",
    "Pashto": "ps", "Persian": "fa", "Polish": "pl", "Portuguese": "pt",
    "Punjabi": "pa", "Pushto": "ps", "Romanian": "ro", "Russian": "ru",
    "Sanskrit": "sa", "Serbian": "sr", "Shona": "sn", "Sindhi": "sd",
    "Sinhala": "si", "Slovak": "sk", "Slovenian": "sl", "Somali": "so",
    "Spanish": "es", "Sundanese": "su", "Swahili": "sw", "Swedish": "sv",
    "Tagalog": "tl", "Tajik": "tg", "Tamil": "ta", "Tatar": "tt",
    "Telugu": "te", "Thai": "th", "Tibetan": "bo", "Turkish": "tr",
    "Turkmen": "tk", "Ukrainian": "uk", "Urdu": "ur", "Uzbek": "uz",
    "Valencian": "ca", "Vietnamese": "vi", "Welsh": "cy", "Yiddish": "yi",
    "Yoruba": "yo",
}

_EXT_MAP = {"json": ".json", "text": ".txt", "srt": ".srt", "vtt": ".vtt", "tsv": ".tsv"}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _post_file(api_url: str, endpoint: str, file_path: str | Path, fields: dict) -> requests.Response:
    with open(file_path, "rb") as f:
        files = {"file": (Path(file_path).name, f)}
        data = {k: str(v) for k, v in fields.items() if v is not None and v != ""}
        return requests.post(f"{api_url}{endpoint}", files=files, data=data, timeout=600)


def _save_result(content: str, suffix: str) -> str:
    out = TEMP_DIR / f"result_{uuid.uuid4().hex[:8]}{suffix}"
    out.write_text(content, encoding="utf-8")
    return str(out)


# ── Tab builders ─────────────────────────────────────────────────────────────

def _transcribe_tab(api_url: str, task: str = "transcribe") -> None:
    label = "Transcribe" if task == "transcribe" else "Translate"

    with gr.Row():
        with gr.Column(scale=1):
            file_in  = gr.File(label="Audio / Video file", file_types=["audio", "video", ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".mp4", ".mkv", ".webm"])
            language = gr.Dropdown(choices=LANGUAGES, value="Auto-detect", label="Language")
            fmt      = gr.Radio(choices=["json", "text", "srt", "vtt", "tsv"], value="json", label="Output format")
            word_ts  = gr.Checkbox(label="Word timestamps", value=False)

            with gr.Accordion("Advanced settings", open=False):
                temperature = gr.Slider(0, 1, value=0, step=0.05, label="Temperature  (0 = deterministic)")
                beam_size   = gr.Number(value=5,    precision=0, label="Beam size")
                best_of     = gr.Number(value=5,    precision=0, label="Best of")
                patience    = gr.Number(value=None, minimum=0,   label="Patience  (beam search, default 1.0)")
                cond_prev   = gr.Checkbox(value=True,  label="Condition on previous text")
                init_prompt = gr.Textbox(lines=2, label="Initial prompt  (primes style / vocabulary)")
                prefix      = gr.Textbox(lines=2, label="Prefix  (prepended to output, appears in result)")
                clip_ts     = gr.Textbox(value="0", label='Clip timestamps  (e.g. "30,60" = only 30–60 s)')
                no_speech   = gr.Slider(0, 1, value=0.6, step=0.05, label="No-speech threshold")
                logprob_thr = gr.Slider(-5, 0, value=-1.0, step=0.1, label="Logprob threshold")
                comp_ratio  = gr.Slider(1, 5, value=2.4,  step=0.1, label="Compression ratio threshold")
                hall_thr    = gr.Number(value=None, label="Hallucination silence threshold (s, needs word timestamps)")
                without_ts  = gr.Checkbox(value=False, label="Without timestamps  (faster, no segment times)")
                suppress_bl = gr.Checkbox(value=True,  label="Suppress blank")
                sample_len  = gr.Number(value=None, precision=0, label="Sample length  (max tokens, leave blank for default)")

            submit = gr.Button(label, variant="primary")

        with gr.Column(scale=1):
            out_text = gr.Textbox(label="Result", lines=25)
            out_json = gr.JSON(label="Result (JSON)", visible=False)
            out_dl   = gr.DownloadButton(label="Download result", visible=False, variant="secondary", size="sm")
            status   = gr.Markdown("")

    def run(file, lang, output_fmt, wts, temp, bs, bo, pat, cond,
            ipr, pfx, clip, nos, lpt, crt, hlt, wots, supbl, samplen):
        if file is None:
            return "", gr.update(visible=False), gr.update(visible=False), "**No file uploaded.**"

        fields = {
            "language":                        LANGUAGE_CODES.get(lang),
            "task":                            task,
            "output_format":                   output_fmt,
            "word_timestamps":                 str(wts).lower(),
            "temperature":                     temp,
            "beam_size":                       int(bs) if bs else None,
            "best_of":                         int(bo) if bo else None,
            "patience":                        pat if pat else None,
            "condition_on_previous_text":      str(cond).lower(),
            "initial_prompt":                  ipr or None,
            "prefix":                          pfx or None,
            "clip_timestamps":                 clip or "0",
            "no_speech_threshold":             nos,
            "logprob_threshold":               lpt,
            "compression_ratio_threshold":     crt,
            "hallucination_silence_threshold": hlt if hlt else None,
            "without_timestamps":              str(wots).lower(),
            "suppress_blank":                  str(supbl).lower(),
            "sample_len":                      int(samplen) if samplen else None,
        }

        try:
            resp = _post_file(api_url, f"/{task}", file.name, fields)
        except requests.exceptions.ConnectionError:
            return "", gr.update(visible=False), gr.update(visible=False), "**API server not reachable.**"

        if resp.status_code != 200:
            return resp.text, gr.update(visible=False), gr.update(visible=False), f"**Error {resp.status_code}**"

        ext = _EXT_MAP.get(output_fmt, ".txt")

        if output_fmt == "json":
            data    = resp.json()
            dl_path = _save_result(json.dumps(data, ensure_ascii=False, indent=2), ext)
            return (
                data.get("text", ""),
                gr.update(value=data, visible=True),
                gr.update(value=dl_path, label=f"Download result{ext}", visible=True),
                "**Done.**",
            )

        dl_path = _save_result(resp.text, ext)
        return (
            resp.text,
            gr.update(visible=False),
            gr.update(value=dl_path, label=f"Download result{ext}", visible=True),
            "**Done.**",
        )

    fmt.change(fn=lambda f: gr.update(visible=(f == "json")), inputs=fmt, outputs=out_json)
    submit.click(
        fn=run,
        inputs=[file_in, language, fmt, word_ts, temperature, beam_size,
                best_of, patience, cond_prev, init_prompt, prefix, clip_ts,
                no_speech, logprob_thr, comp_ratio, hall_thr,
                without_ts, suppress_bl, sample_len],
        outputs=[out_text, out_json, out_dl, status],
    )


def _detect_tab(api_url: str) -> None:
    with gr.Row():
        with gr.Column(scale=1):
            file_in = gr.File(label="Audio / Video file")
            submit  = gr.Button("Detect Language", variant="primary")
        with gr.Column(scale=1):
            top_lang = gr.Textbox(label="Detected language", interactive=False)
            conf_bar = gr.Dataframe(headers=["Language", "Confidence"], label="All language probabilities (sorted)", interactive=False)
            status   = gr.Markdown("")

    def run(file):
        if file is None:
            return "", [], "**No file uploaded.**"
        try:
            resp = _post_file(api_url, "/detect-language", file.name, {})
        except requests.exceptions.ConnectionError:
            return "", [], "**API server not reachable.**"
        if resp.status_code != 200:
            return "", [], f"**Error {resp.status_code}**"
        data = resp.json()
        top  = f"{data['language']}  ({data['confidence'] * 100:.1f}% confidence)"
        rows = [[lang, f"{prob * 100:.2f}%"] for lang, prob in data["all"].items()]
        return top, rows, "**Done.**"

    submit.click(fn=run, inputs=file_in, outputs=[top_lang, conf_bar, status])


def _server_tab(api_url: str) -> tuple:
    health_box = gr.JSON(label="Server health")
    models_box = gr.JSON(label="Downloaded models")
    refresh    = gr.Button("Refresh", variant="secondary")
    status     = gr.Markdown("")

    def fetch():
        try:
            h = requests.get(f"{api_url}/health", timeout=5).json()
            m = requests.get(f"{api_url}/models",  timeout=5).json()
            return h, m, ""
        except Exception as e:
            return {}, {}, f"**Could not reach API:** {e}"

    refresh.click(fn=fetch, inputs=[], outputs=[health_box, models_box, status])
    return health_box, models_box, status, fetch


# ── Public entry point ───────────────────────────────────────────────────────

def create_ui(api_url: str) -> gr.Blocks:
    with gr.Blocks(title="Speech to Text") as demo:
        gr.Markdown("# Speech to Text\nPowered by OpenAI Whisper — upload any audio or video file.")

        with gr.Tabs():
            with gr.Tab("Transcribe"):
                _transcribe_tab(api_url, task="transcribe")

            with gr.Tab("Translate"):
                gr.Markdown("Translates any language to **English**.")
                _transcribe_tab(api_url, task="translate")

            with gr.Tab("Detect Language"):
                _detect_tab(api_url)

            with gr.Tab("Server") as server_tab:
                gr.Markdown(f"API: `{api_url}`")
                health_box, models_box, srv_status, fetch = _server_tab(api_url)

        server_tab.select(fn=fetch, inputs=[], outputs=[health_box, models_box, srv_status])

    return demo
