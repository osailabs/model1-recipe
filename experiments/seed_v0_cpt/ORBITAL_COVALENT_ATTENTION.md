# Orbital Covalent Attention (OCA) — Research Specification for Model 1

> **Status:** Future Attention Experiment Spec (Non-NCM, $\mathrm{Cl}_{4,0}$-Native)  
> **Target Integration:** `experiments/seed_v0_cpt/model.py` (`RingGQA`, `RingSpinDeltaAttn`, `Core(4) × R`) & `packages/kernels/src/model1/kernels/triton/`

---

## 1. Core Hypothesis & Motivation

**Central Hypothesis:** *Intelligence benefits from treating semantic relationships as independently addressable, composable geometric objects rather than transient scalar attention weights.*

Standard scaled dot-product attention computes a read-only convex combination of value vectors:
$$A = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V$$

**Orbital Covalent Attention (OCA)** models tokens as atoms carrying a small set of learnable **orbitals** (feature subspaces) that overlap, resonate in energy, form bounded-valence **covalent bonds** (shared relational representations), suppress incompatible states via **antibonding interference**, and recursively compose into higher-order **molecular structures** across looped core passes (`Core(4) × R`).

| Chemical Property | Model 1 / LLM Equivalent |
| :--- | :--- |
| Atom | Token |
| Atomic orbital ($\psi_{ik}$) | Learned feature subspace (4D vector in $\mathrm{Cl}_{4,0}$) |
| Electron | Unit of representational / bonding capacity |
| Orbital orientation | Geometric direction of $\psi_{ik}$ |
| Orbital overlap ($t_{ij}$) | Geometric / contextual compatibility |
| Energy level ($\epsilon_i$) | Learned scalar resonance level (selectivity beyond dot-product) |
| Bond stabilization ($S_{ij}$) | Effective bonding affinity from 2-orbital Hamiltonian |
| Covalent bond ($B_{ij}$) | Shared oriented relational object ($\psi_i \psi_j \in \mathrm{Cl}_{4,0}^+$) |
| Antibonding orbital ($\psi_{ij}^-$) | Explicit suppression / differential preservation |
| Valence ($V_i$) | Finite bonding budget ($\sum_j b_{ij}^{(k)} \le 1$) |
| Electronegativity | Asymmetric information ownership / gating |
| Hybridization | Context-dependent linear recombination of orbitals |
| Molecular orbital / Molecule | Compositional multi-token representation exposing new orbitals |
| Chemical reaction | Dynamic bond formation, reorganization, and breaking across loops |

---

## 2. Mathematical Formulation

### 2.1 Multi-Orbital Token Representations
Each token $i$ projects its hidden state into $m$ orbitals:
$$X_i = \{\psi_{i1}, \psi_{i2}, \ldots, \psi_{im}\}, \qquad \psi_{ik} \in \mathbb{R}^4$$
Each orbital carries:
- **Orientation:** $\psi_{ik} \in \mathbb{R}^4$ (normalized or Pin(4)-normed)
- **Energy level:** $\epsilon_{ik} \in \mathbb{R}$
- **Valence / occupancy state:** remaining bonding capacity $v_{ik} \in [0, 1]$
- **Phase & amplitude:** constructive vs. destructive sign and output gain

A polysemous token (e.g., *"bank"*) can simultaneously expose financial, geographical, and syntactic orbitals; context determines which orbitals hybridize and bond.

---

### 2.2 Two-Orbital Hamiltonian Bond Stabilization Score
Replace raw dot-product logits with the closed-form lower eigenvalue of the heteronuclear two-orbital Hamiltonian:
$$H_{ij} = \begin{bmatrix} \epsilon_i & t_{ij} \\ t_{ij} & \epsilon_j \end{bmatrix}, \qquad E_{\pm} = \frac{\epsilon_i + \epsilon_j}{2} \pm \sqrt{\left(\frac{\epsilon_i - \epsilon_j}{2}\right)^2 + t_{ij}^2}$$

Defining the energy mismatch $\Delta_{ij} = \frac{\epsilon_i - \epsilon_j}{2}$, the bond stabilization energy simplifies analytically to:
$$S_{ij} = \min(\epsilon_i, \epsilon_j) - E_- = \sqrt{\Delta_{ij}^2 + t_{ij}^2} - |\Delta_{ij}| = \frac{t_{ij}^2}{\sqrt{\Delta_{ij}^2 + t_{ij}^2} + |\Delta_{ij}|}$$

| Energy Mismatch $|\epsilon_i - \epsilon_j|$ | Coupling $t_{ij}$ | Stabilization $S_{ij}$ | Regime |
| :---: | :---: | :---: | :--- |
| `0.0` | `1.0` | `1.000` | Resonant covalent bond ($S_{ij} = |t_{ij}|$) |
| `1.0` | `1.0` | `0.618` | Moderately polar bond |
| `2.0` | `1.0` | `0.414` | Weak polar interaction |
| `5.0` | `1.0` | `0.193` | Perturbative falloff ($\approx t_{ij}^2 / (2|\Delta_{ij}|)$) |
| `10.0` | `1.0` | `0.099` | Near-decoupled |

#### Key Engineering Details for $S_{ij}$
1. **Sign Preservation (Critical):** Raw $S_{ij}$ depends only on $t_{ij}^2$, making $+t_{ij}$ and $-t_{ij}$ indistinguishable. Preserve phase via either:
   - Signed stabilization: $\tilde{S}_{ij} = \operatorname{sign}(t_{ij}) \, S_{ij}$ (smooth surrogate: $\tanh(\kappa t_{ij}) \, S_{ij}$), or
   - Dual-channel logits: bonding score $+S_{ij}$ when $t_{ij} > 0$ and antibonding score $+S_{ij}$ when $t_{ij} < 0$.
2. **Zero-$O(T^2)$-HBM Hardware Paths:**
   - **Fast FlashAttention Prototype (3 extra coords, identical trick to Model 1's `Gaussian-Lens`):** Approximate energy resonance as a quadratic energy lens inside standard FlashAttention:
     $$\text{score}(i, j) = \frac{q_i \cdot k_j}{\sqrt{d}} - \beta_h (\epsilon_i - \epsilon_j)^2$$
     which packs exactly into 3 augmented Q/K coordinates $(-\beta_h \epsilon_i^2,\, 2\beta_h \epsilon_i,\, -\beta_h)$ and $(1,\, \epsilon_j,\, \epsilon_j^2)$ with zero $T \times T$ materialization.
   - **Exact Blackwell Triton SRAM Kernel:** Because $S_{ij}$ only requires loading two scalar vectors $\epsilon_q[B,H,T]$ and $\epsilon_k[B,H,T]$ into registers alongside $(Q_i, K_j)$, exact $S_{ij}$ can be computed **inside a fused Triton FlashAttention tile** with $O(T)$ HBM.

---

### 2.3 Bonding & Antibonding Interference
Symmetric (bonding) and antisymmetric (antibonding) orbital combinations:
$$\psi_{ij}^{+} = \frac{\psi_i + \psi_j}{\sqrt{2}}, \qquad \psi_{ij}^{-} = \frac{\psi_i - \psi_j}{\sqrt{2}}, \qquad B_{ij} = g_{ij}^{+}\psi_{ij}^{+} - g_{ij}^{-}\psi_{ij}^{-}$$

> **Linear-Collapse Guard:** Notice that if $B_{ij}$ is summed linearly over $j$ without a nonlinearity or bilinear product:
> $$\sum_j B_{ij} = \frac{1}{\sqrt{2}}\!\left(\sum_j (g_{ij}^+ - g_{ij}^-)\right)\psi_i + \frac{1}{\sqrt{2}}\sum_j (g_{ij}^+ + g_{ij}^-)\psi_j$$
> which reduces to a gated self-residual plus signed attention (similar to `DiffAttn`). To obtain **non-reducible** constructive/destructive interference, pair bonding/antibonding gates with either:
> 1. The **bilinear $\mathrm{Cl}_{4,0}$ Clifford geometric product** below, or
> 2. A shared nonlinear bond MLP over **top-$k$ sparse candidate partners** ($O(Nmk)$, fast for $k \in \{2, 4\}$).

---

### 2.4 Native $\mathrm{Cl}_{4,0}$ Clifford Geometric Product Bonds & $O(T)$ Shortcut
Model 1 already operates in $\mathrm{Cl}_{4,0}$ (`Pin(4)` RMSNorm + `Spin(4)` rotors, where the 8D even subalgebra splits isomorphically as $\mathrm{Cl}_{4,0}^+ \cong \mathbb{H}_L \oplus \mathbb{H}_R$).

Represent each orbital as a 4D vector $\psi_i \in \mathbb{R}^4$ and form a covalent bond via the **geometric product**:
$$B_{ij} = \psi_i \psi_j = \underbrace{\psi_i \cdot \psi_j}_{\text{1 scalar overlap}} + \underbrace{\psi_i \wedge \psi_j}_{\text{6 oriented bivectors } (xy, xz, xw, yz, yw, zw)}$$

#### Exact Algebraic Composition & Unbinding
For unit 4D orbitals $A, B, C$ ($B^2 = 1$ in Euclidean $\mathrm{Cl}_{4,0}$):
- **Transitive Bond Composition:**
  $$B_{AB} B_{BC} = (AB)(BC) = A(B^2)C = AC$$
- **Exact Constituent Recovery (Unbinding):**
  $$A(AB) = (A^2)B = B$$

*(Note: For typed semantic relations where predicate composition must preserve relation identity, attach learned predicate rotors $R_p \in \mathrm{Spin}(4)$ so $B_{AB}^{(p)} = A R_p B$.)*

#### The $O(T)$ Distributivity Shortcut (Zero $T \times T$ Bond Tensor!)
Because the Clifford geometric product is **bilinear and distributive**, the attention-weighted superposition of all pairwise covalent bonds with query orbital $\psi_i$ factors exactly:
$$\bar{B}_i = \sum_{j \le i} a_{ij}\,(\psi_i \psi_j) \;=\; \psi_i \!\left(\sum_{j \le i} a_{ij}\,\psi_j\right) \;=\; \psi_i \cdot \bar{v}_i \;+\; \psi_i \wedge \bar{v}_i$$
where $\bar{v}_i = \sum_{j \le i} a_{ij} \psi_j$ is produced by **standard $O(T)$-HBM FlashAttention**!  
Computing $\bar{B}_i$ therefore requires **zero $O(T^2)$ bond-tensor materialization**—just one fused $O(T)$ geometric product (two quaternion multiplies per 4D orbital block) after SDPA!

#### Natural Synergy with `Core(4) × R` Looped Reasoning
- **Loop Pass `r = 0`:** Forms atomic covalent bonds $B_{AB} = \psi_A \psi_B$ (e.g., *"red car"*, *"old bridge"*).
- **Loop Pass `r = 1..3`:** Treats prior 8D even-subalgebra bond representations as active orbitals and composes them recursively ($B_{AB} B_{BC} = AC$) across passes—giving `R=3` and `R=4` an explicit algebraic multi-hop composition engine.

---

### 2.5 Valence Constraints ($\sum_j b_{ij}^{(k)} \le 1$) & Causal Memory
Valence splits cleanly into two complementary mechanisms under causal autoregressive decoding:

1. **Row-Side Valence (Query Budget, `O(1)` in FlashAttention):**  
   Each orbital $k$ of token $i$ has at most unit total bond occupancy $\sum_{j \le i} b_{ij}^{(k)} \le 1$. Adding a learned **"lone-pair / unbonded" void logit** $\ell_{\text{void}}^{(k)}$ to the denominator of softmax (or using `entmax-1.5` / `sparsemax`) lets an orbital remain partially or fully unbonded when no resonant partner exists:
   $$b_{ij}^{(k)} = \frac{\exp(s_{ij}^{(k)})}{\exp(\ell_{\text{void}}^{(k)}) + \sum_{u \le i} \exp(s_{iu}^{(k)})} \implies \sum_{j \le i} b_{ij}^{(k)} \le 1$$
2. **Column-Side Valence (Key Competition / Bond Breaking, Causal State Recurrence):**  
   Preventing a past token $j$ from bonding with infinitely many future tokens cannot be done in pure parallel softmax without leaking future usage. Instead, **causal valence consumption is mathematically equivalent to fast-weight erasure in `Spin(4)-DeltaNet`**:
   $$S_t = e^{g_t}\!\left(I - \beta_t k_t k_t^\top\right) L(C_t) S_{t-1} L(D_t)^\top + \beta_t k_t v_t^\top$$
   When a future token bonds strongly with orbital direction $k_t$, the Householder factor $(I - \beta_t k_t k_t^\top)$ **consumes / erases** that orbital's remaining occupancy in $S_t$ and replaces it with the newly formed molecular bond!

---

## 3. Architectural Dataflow & Complexity

```mermaid
flowchart TD
    X["Token Hidden State h_t (Ring-Normed)"] --> O["Orbital Projection (4D Vectors psi_ik + Energies eps_ik)"]
    O --> E["Hamiltonian Energy Resonance S_ij (SRAM / 3-Coord Lens)"]
    O --> V["Row Valence Gate (Lone-Pair Void Slot / Sparsemax)"]
    E --> V
    V --> A["Causal Orbital Aggregation v_bar_i = sum_j b_ij psi_j"]
    O --> G["O(T) Cl(4,0) Geometric Product B_i = psi_i * v_bar_i (1 Scalar + 6 Bivectors)"]
    A --> G
    G --> H["Hybridization & Bonding/Antibonding Gate"]
    H --> R["Residual Update -> Next Core(4) Loop Pass (Recursive Bond Composition)"]
```

| Variant | Training Complexity | HBM Memory | Notes |
| :--- | :---: | :---: | :--- |
| Dense standard attention | $O(N^2 d)$ | $O(Nd)$ (Flash) | Baseline |
| Naive pairwise orbital bonds | $O(N^2 m^2)$ | $O(N^2 m)$ | Avoid — too memory-heavy |
| **Distributive $\mathrm{Cl}_{4,0}$ OCA (Flash / Triton)** | **$O(N^2 d)$** | **$O(Nd)$** | **Exact weighted $\mathrm{Cl}_{4,0}$ bonds via $\psi_i \bar{v}_i$** |
| **Sparse top-$k$ nonlinear OCA** | **$O(N m k d)$** | **$O(N m k)$** | True nonlinear bond MLP for $k \in \{2, 4\}$ |
| **DeltaNet Valence-Erasure OCA** | **$O(N d^2 / H)$** | **$O(Nd)$** | $O(1)$ decode state + causal column valence |

---

## 4. Model-1 Staged Implementation & Validation Plan

All stages obey Model 1's strict engineering invariants: **zero-shock `alpha_init = 0.0` attach**, **ring-isolated `grow_rings_()` width growth**, **exact autoregressive causality**, and **`torch.compile(fullgraph=True)` with zero graph breaks**.

### Stage 1 — `OCA-v1`: Energy-Resonant + Distributive $\mathrm{Cl}_{4,0}$ Bond Attention (`RingGQA` Drop-In)
- **What to add inside `RingGQA` (`experiments/seed_v0_cpt/model.py`):**
  1. **Scalar Orbital Energies** $\epsilon_q, \epsilon_k$ per head via ring-isolated linear projection (zero-init `alpha_energy = 0.0`). Start with the 3-coord FlashAttention energy lens $-\beta_h (\epsilon_i - \epsilon_j)^2$ (composable directly with `Gaussian-Lens`!), then upgrade to an exact Blackwell Triton SRAM kernel for signed Hamiltonian $\operatorname{sign}(t_{ij}) S_{ij}$.
  2. **Lone-Pair Void Slot** $\ell_{\text{void}}$ (1 learnable scalar per head) enforcing strict row-side valence $\sum_{j \le i} b_{ij} \le 1$.
  3. **$O(T)$ Distributive $\mathrm{Cl}_{4,0}$ Bond Head Output:** Reshape each `d_head = 64` vector into `16` 4D orbitals, compute exact `psi_q * v_bar` (`scalar + 6 bivectors`), project back to `d_head` with zero-init gate `alpha_bond = 0.0`.
- **A/B Gate:** `50M`-token cold-start (`d=512`, `64K` BPE) head-to-head against our current non-NCM winner (`OSAI-Softmax + Gaussian-Lens`), measuring held-out 4-domain BPB, `R2 → R3 → R4` loop gain, 160-prompt OOD reasoning (especially `logic_bind` and `algebra`), and steady-state `tok/s`.

### Stage 2 — `OCA-v2`: Cross-Loop Recursive Bond Composition (`B_AB B_BC = AC`)
- Carry the `6`-bivector even-subalgebra bond tensor across `Core(4)` loop passes `r = 0 → 1 → 2 → 3` (generalizing `Cross-Loop Q/K` into true **Clifford product composition** across passes!).
- Specifically test whether `OCA-v2` unlocks a larger `R2 → R3 → R4` multi-hop reasoning jump on `arith_s2`, `algebra`, `logic_bind`, and `counterfactual` probes without hurting throughput.

### Stage 3 — `OCA-v3`: Dynamic Valence & Bond Breaking (`OCA + Spin(4)-DeltaNet` / Sparse Top-$k$)
- Test two complementary dynamic-valence mechanisms:
  - **Hybrid Causal Valence:** Pair `OCA-v2` full-attention layer with 3 `Spin(4)-DeltaNet` layers where Householder updates model orbital valence consumption & bond breaking in $O(T)$ time.
  - **Sparse Top-$k$ Molecular Memory:** Maintain $M$ fixed-size molecular slots (`k = 2..4` sparse bonds per orbital) with nonlinear bonding/antibonding updates for long-context hierarchical compression ($O(NmM)$).

---

## 5. Verification Checklist (Before Any Training Run)
- [ ] **Zero-shock Step-0 parity:** `max_logit_drift < 1e-5` on FP32 when attaching OCA gates to a pretrained checkpoint.
- [ ] **Strict autoregressive causality:** Perturbing tokens at $t \ge t_0$ produces `< 1e-5` diff on all logits $t < t_0$ across `R = 2, 3, 4` loops.
- [ ] **Zero-shock `grow_width_()` + SafeTensors roundtrip:** `max_logit_drift < 1e-5` before/after width growth and checkpoint reload.
- [ ] **Fullgraph compilation:** `torch.compile(fullgraph=True)` passes with **0 graph breaks** across `R = 2, 3, 4` in BF16 autocast.
- [ ] **Triton parity (if custom Hamiltonian kernel added):** FP64 NumPy reference parity verified in `packages/kernels/`.
