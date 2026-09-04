# General-PDE-Transformer-Operator (GPTO)

GPTO is a neural operator architecture that replaces self-attention with learnable PDE evolution dynamics. It uses data-adaptive PDE kernels for efficient field-to-field modeling while retaining the ability to incorporate physics-inspired priors.

An important question in the field of AI is how to build a foundation model for physical modeling. A key difference between vision modeling and physical modeling lies in the required level of fidelity. Physical systems such as fluids, plasmas, and deformable materials often require high-resolution spatial-temporal discretizations to capture fine-scale dynamics. Unlike natural images, where a $$256 \times 256$$ grid may be sufficient for many tasks, physical simulations may involve three spatial dimensions plus time, with hundreds or thousands of grid points along each dimension. In this setting, the quadratic complexity of Transformer attention becomes a major bottleneck: as the number of grid points increases, the cost of pairwise token interactions grows prohibitively. GPTO seeks to combine efficient global dependency modeling with the ability to encode physical priors.

Traditional Transformers model nonlocal dependencies by computing pairwise scaled dot-product attention between tokens, which incurs $$O(n^2)$$ complexity. In contrast, GPTO models global interactions in the spectral domain using the Fourier transform, which can be efficiently implemented with the Fast Fourier Transform (FFT). Specifically, long-range token dependencies are modeled through the evolution of a learnable PDE-induced spectral operator,

$$
\mathcal{F}^{-1}\left[
K_h(\xi;\theta_h)\mathcal{F}(X)
\right],
$$

where the spectral kernel is parameterized as

$$
K_h(\xi;\theta_h)=\exp\left(t_h p_h(\xi;\theta_h)\right).
$$

Here, $$p_h(\xi;\theta_h)$$ is a learnable PDE symbol that characterizes the frequency-domain dynamics of the $$h$$-th token-mixing head. This formulation is motivated by the fact that many PDE evolution operators admit similar spectral forms. For example, the heat equation corresponds to $$p(\xi)=-\alpha|\xi|^2$$, the advection equation corresponds to $$p(\xi)=-i c\cdot\xi$$, and reaction-diffusion dynamics can be represented by $$p(\xi)=r-\alpha|\xi|^2$$. Damped wave dynamics can also be expressed through an oscillatory spectral kernel,

$$
K(\xi,t)=e^{-\alpha t/2}
\left[
\cos(\omega_\xi t)
+
\frac{\sin(\omega_\xi t)}{\omega_\xi}(\cdots)
\right].
$$

Instead of prescribing a fixed PDE, GPTO learns $$p_h(\xi;\theta_h)$$ directly from data. This allows each head to adapt its PDE dynamics to the target problem while retaining a physics-inspired spectral structure for long-range token mixing.

GPTO is motivated by WaveFormer. WaveFormer shows that a fixed wave-equation-based propagation operator can replace self-attention for efficient long-range token mixing. GPTO generalizes this idea by replacing the prescribed wave equation with a learnable family of PDE-induced spectral evolution operators. In this sense, GPTO extends WaveFormer's fixed wave-equation kernel to data-adaptive PDE dynamics.

The resemblance to FNO is structural rather than motivational: both use spectral operators because Fourier-domain kernels provide an efficient way to model nonlocal interactions. However, FNO typically learns unconstrained Fourier weights, while GPTO parameterizes each spectral kernel through a learnable PDE symbol and wraps the resulting operators into a Transformer-style architecture with gated multi-head PDE mixing. As a result, GPTO combines the efficiency of spectral neural operators with the modular token-mixing design of Transformers and the inductive bias of learnable PDE evolution.
