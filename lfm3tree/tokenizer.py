"""LFM3 tokenizer and chat template without transformers: `tokenizers` for tokenizer.json, jinja2 for
chat_template.jinja (rendered the way transformers' apply_chat_template does)."""
import json
import os
from datetime import datetime

import jinja2
import jinja2.ext
import jinja2.nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


class _Generation(jinja2.ext.Extension):
    """{% generation %}...{% endgeneration %} (used by transformers to mark assistant tokens): render the body."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


class LFM3Tokenizer:
    def __init__(self, hf_dir):
        self.tk = Tokenizer.from_file(os.path.join(hf_dir, "tokenizer.json"))
        cfg = json.load(open(os.path.join(hf_dir, "tokenizer_config.json"), encoding="utf-8"))
        self.bos_token, self.eos_token = cfg["bos_token"], cfg["eos_token"]
        self.bos_token_id = self.tk.token_to_id(self.bos_token)
        self.eos_token_id = self.tk.token_to_id(self.eos_token)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols, _Generation])
        env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False, ensure_ascii=False: \
            json.dumps(x, indent=indent, separators=separators, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
        env.globals["raise_exception"] = _raise
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self.template = env.from_string(open(os.path.join(hf_dir, "chat_template.jinja"), encoding="utf-8").read())

    def token_to_id(self, s):
        return self.tk.token_to_id(s)

    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tk.decode(ids, skip_special_tokens=False)

    def chat(self, messages, tools=None, **kw):
        """Prompt string for a list of {role, content} messages, ending with the assistant turn opener."""
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=True,
                                    bos_token=self.bos_token, eos_token=self.eos_token, **kw)

    def encode_chat(self, messages, **kw):
        return self.encode(self.chat(messages, **kw))
