#!/usr/bin/env python3
"""
MICROTEST INTEGRACIÓN E7 — Trainer -> Accelerate -> AIE -> theta

No carga Dolphin, no lee Cimiento y no modifica la Forja.
Objetivo: comprobar EN EL ENTORNO REAL DE Z6 que max_grad_norm=0.0
no recorta el gradiente antes de Z6AcumulativoIntraEpoch.step().

Criterio fuerte:
  ||Δtheta|| == LR * ||g_pre_step||
y además g_pre_step debe ser deliberadamente > 1.

Si Trainer/Accelerate recorta o transforma g antes de optimizer.step(),
la sonda del AIE lo verá y/o la igualdad con el gradiente observado
tras backward no se sostendrá.
"""
import math
import tempfile
import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments, TrainerCallback

torch.set_default_dtype(torch.float32)

PASS = 0
FAIL = 0

def check(nombre, condicion, detalle=""):
    global PASS, FAIL
    if condicion:
        PASS += 1
        print(f"[PASS] {nombre}" + (f" | {detalle}" if detalle else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {nombre}" + (f" | {detalle}" if detalle else ""), flush=True)

class TinyDataset(Dataset):
    def __len__(self):
        return 1
    def __getitem__(self, idx):
        # x=1000 provoca gradiente enorme con w=1 y target=0:
        # loss=(w*x)^2 => grad=2*x^2*w = 2,000,000
        return {
            "x": torch.tensor([1000.0], dtype=torch.float32),
            "y": torch.tensor([0.0], dtype=torch.float32),
        }

class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    def forward(self, x=None, y=None, **kwargs):
        pred = self.w * x
        loss = ((pred - y) ** 2).mean()
        return {"loss": loss}

class Z6AcumulativoIntraEpoch(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-6, eps=1e-8, weight_decay=0.0):
        if weight_decay != 0.0:
            raise ValueError("Este microtest exige weight_decay=0.")
        super().__init__(params, dict(lr=lr, eps=eps, weight_decay=weight_decay))
        self.epoch_step = 0
        self.grad_seen_l2 = None
        self.delta_seen_l2 = None
        self.theta_before = None
        self.theta_after = None

    @torch.no_grad()
    def step(self, closure=None):
        self.epoch_step += 1
        grad_sq = 0.0
        delta_sq = 0.0
        before = []
        after = []
        for group in self.param_groups:
            lr = float(group["lr"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                before.append(p.detach().clone())
                gl2 = float(g.norm(2).item())
                grad_sq += gl2 * gl2
                delta_sq += (lr * gl2) ** 2
                p.add_(g, alpha=-lr)
                after.append(p.detach().clone())
        self.grad_seen_l2 = math.sqrt(grad_sq)
        self.delta_seen_l2 = math.sqrt(delta_sq)
        self.theta_before = before
        self.theta_after = after
        print(
            f"[SONDA-AIE] grad recibido={self.grad_seen_l2:.12e} | "
            f"delta esperado/aplicado={self.delta_seen_l2:.12e}",
            flush=True,
        )

class GradProbeCallback(TrainerCallback):
    """
    on_pre_optimizer_step ocurre después del backward y después de la fase de
    clipping de Trainer/Accelerate, justo antes de optimizer.step.
    """
    def __init__(self, model):
        self.model = model
        self.grad_pre_step = None

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        vals = []
        for p in self.model.parameters():
            if p.grad is not None:
                vals.append(float(p.grad.detach().norm(2).item()))
        self.grad_pre_step = math.sqrt(sum(v*v for v in vals))
        print(f"[SONDA-PRE-STEP] ||g||2={self.grad_pre_step:.12e}", flush=True)
        return control

def main():
    print("=" * 78)
    print("MICROTEST E7 — RUTA REAL Trainer -> Accelerate -> AIE")
    print("=" * 78)

    model = TinyModel()
    ds = TinyDataset()
    lr = 1e-6
    optimizer = Z6AcumulativoIntraEpoch(model.parameters(), lr=lr, weight_decay=0.0)
    probe = GradProbeCallback(model)

    with tempfile.TemporaryDirectory(prefix="agio_e7_microtest_") as td:
        args = TrainingArguments(
            output_dir=td,
            num_train_epochs=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            learning_rate=lr,
            max_grad_norm=0.0,
            weight_decay=0.0,
            warmup_steps=0,
            lr_scheduler_type="constant",
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            bf16=False,
            fp16=False,
            report_to="none",
            save_strategy="no",
            logging_strategy="no",
            disable_tqdm=True,
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=ds,
            optimizers=(optimizer, None),
            callbacks=[probe],
        )

        w0 = float(model.w.detach().item())
        trainer.train()
        w1 = float(model.w.detach().item())

    g_pre = probe.grad_pre_step
    g_aie = optimizer.grad_seen_l2
    delta_real = abs(w1 - w0)
    delta_formula = lr * g_aie if g_aie is not None else float("nan")

    print("\n--- MEDIDAS ---")
    print(f"w antes                 = {w0:.12e}")
    print(f"w después               = {w1:.12e}")
    print(f"||g|| pre optimizer     = {g_pre:.12e}" if g_pre is not None else "||g|| pre optimizer = N/A")
    print(f"||g|| recibido por AIE  = {g_aie:.12e}" if g_aie is not None else "||g|| recibido por AIE = N/A")
    print(f"|Δtheta| real           = {delta_real:.12e}")
    print(f"LR * ||g_AIE||          = {delta_formula:.12e}")

    check("Gradiente deliberadamente > 1",
          g_pre is not None and g_pre > 1.0,
          f"g={g_pre}" if g_pre is not None else "N/A")

    check("Trainer/Accelerate entrega a AIE el mismo gradiente observado pre-step",
          g_pre is not None and g_aie is not None and math.isclose(g_pre, g_aie, rel_tol=1e-7, abs_tol=1e-7),
          f"pre={g_pre} AIE={g_aie}")

    # Para w0=1, x=1000, y=0, grad analítico = 2,000,000.
    grad_analitico = 2_000_000.0
    check("max_grad_norm=0.0 no recorta el gradiente analítico enorme",
          g_aie is not None and math.isclose(g_aie, grad_analitico, rel_tol=1e-6, abs_tol=1e-3),
          f"AIE={g_aie} esperado={grad_analitico}")

    check("Update real satisface |Δtheta| = LR * ||g||",
          math.isclose(delta_real, delta_formula, rel_tol=1e-6, abs_tol=1e-7),
          f"real={delta_real} fórmula={delta_formula}")

    # Con lr=1e-6 y grad=2e6, w debe pasar exactamente de +1 a -1 (salvo FP32).
    check("Resultado físico esperado w: +1 -> -1",
          math.isclose(w1, -1.0, rel_tol=1e-6, abs_tol=1e-6),
          f"w_final={w1}")

    print("\n" + "=" * 78)
    print(f"RESULTADO: PASS={PASS} | FAIL={FAIL}")
    if FAIL == 0:
        print("MICROTEST DE INTEGRACIÓN: APROBADO")
        print("En este entorno, max_grad_norm=0.0 dejó pasar intacto un gradiente de 2e6.")
    else:
        print("MICROTEST DE INTEGRACIÓN: NO APROBADO — NO ARRANCAR E7 hasta revisar.")
    print("=" * 78)
    raise SystemExit(0 if FAIL == 0 else 1)

if __name__ == "__main__":
    main()
