import json
import os

import torch


def get_save_dir():
    save_dir = os.path.join(os.getcwd(), "checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(save_dir, "results"), exist_ok=True)
    return save_dir


def _path(save_dir, model_name, suffix=""):
    return os.path.join(save_dir, f"{model_name}{suffix}")


# guarda en .tmp y luego renombra, asi no se corrompe si se corta la sesion
def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _plain(history):
    out = {}
    for k, v in history.items():
        if isinstance(v, list):
            out[k] = [float(x) for x in v]
        elif hasattr(v, "item"):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def save_history_json(history, model_name, save_dir):
    with open(_path(save_dir, model_name, "_history.json"), "w") as f:
        json.dump(_plain(history), f, indent=2)


def save_experiment(model, optimizer, history, model_name, save_dir):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "history": _plain(history),
    }
    _atomic_save(checkpoint, _path(save_dir, model_name, ".pt"))
    save_history_json(history, model_name, save_dir)


def load_experiment(model, model_name, save_dir, device="cuda"):
    path = _path(save_dir, model_name, ".pt")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint["history"]


def experiment_exists(model_name, save_dir):
    return os.path.exists(_path(save_dir, model_name, ".pt"))


def is_finished(model_name, save_dir):
    ckpt = load_resume_checkpoint(model_name, save_dir, "cpu")
    return bool(ckpt and ckpt.get("finished"))


def save_resume_checkpoint(model_name, save_dir, model, optimizer, scheduler, scaler,
                           history, epoch, best_val, bad_epochs):
    checkpoint = {
        "finished": False,
        "epoch": epoch,
        "best_val": best_val,
        "bad_epochs": bad_epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "history": _plain(history),
    }
    _atomic_save(checkpoint, _path(save_dir, model_name, "_last.pt"))
    save_history_json(history, model_name, save_dir)


def load_resume_checkpoint(model_name, save_dir, device="cuda"):
    path = _path(save_dir, model_name, "_last.pt")
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location=device, weights_only=False)


# marca terminado y deja _last.pt ligero
def finalize_experiment(model_name, save_dir, history):
    history = _plain(history)
    _atomic_save({"finished": True, "history": history}, _path(save_dir, model_name, "_last.pt"))
    best_path = _path(save_dir, model_name, ".pt")
    if os.path.exists(best_path):
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        best["history"] = history
        _atomic_save(best, best_path)
    save_history_json(history, model_name, save_dir)


def load_history(model_name, save_dir):
    with open(_path(save_dir, model_name, "_history.json")) as f:
        return json.load(f)
