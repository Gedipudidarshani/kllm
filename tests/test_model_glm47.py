"""GLM-4.7-Flash wiring: the registry entry, the kernel config it renders, the
llama-server argv it produces, and the tensor-split fallback that launches it on 2x T4.
Pure: no Kaggle, no network, no GPU."""
import subprocess, types

import pytest

from gateway import common, media, scheduler
from tests.kernel_loader import load_kernel, llama_argv

KEY = "glm-4.7-flash"


def test_registry_entry_is_valid_and_stays_within_2xt4():
    models = common.load_models()
    assert KEY in models
    m = models[KEY]
    assert m["hf"] == "unsloth/GLM-4.7-Flash-GGUF"
    assert m["quant"] == "Q4_K_XL"
    assert m["file"] == "GLM-4.7-Flash-UD-Q4_K_XL.gguf"
    assert m["ctx"] == 65536                     # 64K f16 KV is ~6.7 GB; 128K does not load on 2xT4
    assert m["vram_gb"] == 26
    assert media.problems(m) == []
    assert media.kind(m) == "chat"
    assert {"thinking", "long-context", "coding", "moe"} <= set(m["tags"])
    args = m["args"]
    for flag, value in (("--temp", "0.7"), ("--top-p", "1.0"), ("--min-p", "0.01"),
                        ("--repeat-penalty", "1.0"),
                        ("--cache-type-k", "f16"), ("--cache-type-v", "f16"),
                        ("-sm", "layer")):            # deepseek2 MLA cannot tensor-split
        assert args[args.index(flag) + 1] == value


def test_resolve_model_returns_the_entry_under_its_key():
    m = common.resolve_model(KEY)
    assert m["key"] == KEY and m["ctx"] == 65536
    assert m["hf"] == "unsloth/GLM-4.7-Flash-GGUF"
    # the scheduler's alias table must not shadow the new registry key
    assert scheduler.resolve_model(KEY, common.load_models(), "qwen3.8-27b", []) == KEY


def test_kernel_cfg_carries_the_model_its_quant_and_context():
    mod = load_kernel(KEY)
    assert mod.CFG["model_hf"] == "unsloth/GLM-4.7-Flash-GGUF"
    assert mod.CFG["model_quant"] == "Q4_K_XL"
    assert mod.CFG["model_file"] == "GLM-4.7-Flash-UD-Q4_K_XL.gguf"
    assert mod.CFG["model_ctx"] == 65536
    assert not mod.CFG.get("mmproj_url")
    assert not mod.CFG.get("chat_template")      # GLM's own template ships inside the GGUF


def test_llama_argv_pins_the_file_and_lets_the_entry_win_over_the_defaults():
    argv = llama_argv(KEY)
    assert argv[:5] == ["/bin/llama-server", "-hfr", "unsloth/GLM-4.7-Flash-GGUF",
                        "-hff", "GLM-4.7-Flash-UD-Q4_K_XL.gguf"]
    assert "-hf" not in argv                       # exact file, not repo:quant
    assert "--jinja" in argv and "--no-webui" in argv
    assert argv[argv.index("-ngl") + 1] == "99"
    assert argv[argv.index("-c") + 1] == "65536"
    assert argv[argv.index("-fa") + 1] == "on"
    for flag, value in (("--temp", "0.7"), ("--top-p", "1.0"), ("--min-p", "0.01"),
                        ("--repeat-penalty", "1.0"), ("-sm", "layer")):
        assert argv[argv.index(flag) + 1] == value
    assert "tensor" not in argv               # tensor split is not implemented for 'deepseek2'
    # the kernel default is q8_0; the entry's f16 KV must be the last word on both
    assert [a for a in argv if a == "--cache-type-k"] == ["--cache-type-k", "--cache-type-k"]
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--cache-type-k"] == ["q8_0", "f16"]
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--cache-type-v"] == ["q8_0", "f16"]

def test_layer_split_fallback_only_fires_when_llama_cpp_rejects_tensor_split():
    mod = load_kernel(KEY)
    refused = ("E llama_model_load: error loading model: LLAMA_SPLIT_MODE_TENSOR "
               "not implemented for architecture 'deepseek2'")
    assert mod._sm_layer_fallback(["-sm", "tensor", "-c", "8"], refused) == ["-sm", "layer", "-c", "8"]
    assert mod._sm_layer_fallback(["--split-mode=tensor", "-c", "8"], refused) == ["--split-mode=layer", "-c", "8"]
    assert mod._sm_layer_fallback(["-sm", "layer", "-c", "8"], refused) is None
    assert mod._sm_layer_fallback(["-sm", "tensor"], "CUDA error: out of memory") is None
    assert mod._sm_layer_fallback(["-c", "8"], refused) is None          # nothing to swap


def _kernel_with_fake_llama(mod, tmp_path, monkeypatch, log_by_attempt):
    """Drive start_llama without a GPU: spawns are recorded, each attempt writes its own log text."""
    spawned, events = [], []
    log_file = tmp_path / "llama-server.log"
    real_open = open

    class Proc:
        def __init__(self):
            self.killed = False

        def poll(self):
            return None

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            return 0

    def fake_popen(argv, **kw):
        spawned.append(list(argv))
        text = log_by_attempt[len(spawned) - 1]
        if text:
            kw["stdout"].write(text)
            kw["stdout"].flush()
        return Proc()

    def fake_open(path, *a, **k):
        return real_open(str(log_file), *a, **k) if str(path) == "/kaggle/working/llama-server.log" \
            else real_open(path, *a, **k)

    def offline(*a, **k):
        raise OSError("offline test")

    monkeypatch.setattr(mod, "subprocess", types.SimpleNamespace(Popen=fake_popen, STDOUT=subprocess.STDOUT))
    monkeypatch.setattr(mod, "_download_watch", lambda srv: None)
    monkeypatch.setattr(mod, "open", fake_open, raising=False)   # shadow the builtin for this module
    monkeypatch.setattr(mod, "ntfy", lambda ev, **kw: events.append((ev, kw)) or True)
    monkeypatch.setattr(mod, "urllib", types.SimpleNamespace(
        request=types.SimpleNamespace(Request=offline, urlopen=offline)))
    return spawned, events


def test_a_rejected_tensor_split_relaunches_with_a_layer_split(tmp_path, monkeypatch):
    mod = load_kernel(KEY)
    mod.CFG["model_args"] = ["-sm", "tensor"]      # any entry that still asks for tensor split
    refused = "E llama_model_load: LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'deepseek2'\n"
    spawned, events = _kernel_with_fake_llama(mod, tmp_path, monkeypatch, [refused, ""])
    health = iter([False, True])
    monkeypatch.setattr(mod, "wait_health", lambda port, timeout, proc=None: next(health))

    mod.start_llama("/bin/llama-server")

    assert len(spawned) == 2
    assert spawned[0][spawned[0].index("-sm") + 1] == "tensor"
    assert spawned[1][spawned[1].index("-sm") + 1] == "layer"
    assert spawned[0][:2] == spawned[1][:2]                    # same binary, same model file
    assert [e for e, _ in events] == ["downloading", "warning"]
    assert events[1][1]["stage"] == "split_mode"


def test_a_second_failed_load_reports_the_log_tail_and_exits(tmp_path, monkeypatch):
    mod = load_kernel(KEY)
    mod.CFG["model_args"] = ["-sm", "tensor"]
    refused = "E llama_model_load: LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'deepseek2'\n"
    oom = "E CUDA error: out of memory (2x T4, 64K f16 KV)\n"
    spawned, events = _kernel_with_fake_llama(mod, tmp_path, monkeypatch, [refused, oom])
    monkeypatch.setattr(mod, "wait_health", lambda port, timeout, proc=None: False)

    with pytest.raises(SystemExit) as exc:
        mod.start_llama("/bin/llama-server")

    assert exc.value.code == 1
    assert len(spawned) == 2                                   # retried exactly once, never loops
    assert [e for e, _ in events] == ["downloading", "warning", "error"]
    assert events[-1][1]["stage"] == "server_health"
    assert "out of memory" in events[-1][1]["tail"]
