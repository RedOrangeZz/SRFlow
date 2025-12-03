"""
Flow Matching Implementation for training and sampling.
Implements the Conditional Flow Matching (CFM) objective with optimal transport paths.
"""
import torch
import torch.nn.functional as F
from typing import Tuple, List, Optional, Union
from dataclasses import dataclass
from tqdm import tqdm


@dataclass
class FlowMatchingConfig:
    """Configuration for flow matching."""
    total_time_steps: int = 1000
    epsilon: float = 1e-5
    use_optimal_transport: bool = True
    loss_type: str = "l2"  # "l2", "l1", "huber"
    sampling_method: str = "euler"  # "euler", "rk4", "dopri5"
    adaptive_step_size: bool = False
    min_step_size: float = 1e-3
    max_step_size: float = 1e-1


class FlowMatcher:
    """
    Implementation of Conditional Flow Matching for generative modeling.
    Supports both training and sampling with various numerical integrators.
    """

    def __init__(self, model: torch.nn.Module, config: FlowMatchingConfig):
        """
        Initialize Flow Matcher.

        Args:
            model: Neural network predicting the velocity field
            config: Flow matching configuration
        """
        self.model = model
        self.config = config
        self.total_steps = config.total_time_steps

        # Register buffer for optimal transport paths
        self.register_ot_paths()

    def register_ot_paths(self):
        """Register optimal transport paths as buffer if needed."""
        if self.config.use_optimal_transport:
            # Linear optimal transport path parameters
            self.mu_t = lambda t: t
            self.sigma_t = lambda t: 1 - t
        else:
            # Gaussian path parameters
            self.mu_t = lambda t: 0
            self.sigma_t = lambda t: torch.sqrt(1 - t ** 2)

    def get_conditional_flow_tuple(self,
                                   x_1: torch.Tensor,
                                   mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate training tuple for conditional flow matching.

        Args:
            x_1: Clean target image [B, C, H, W]
            mask: Binary mask [B, C, H, W], 1 for known regions

        Returns:
            Tuple of (x_t, t_idx, x_known, u_t_target)
            - x_t: Interpolated point at time t
            - t_idx: Time index for embedding
            - x_known: Known values
            - u_t_target: Target velocity field
        """
        batch_size = x_1.shape[0]
        device = x_1.device

        # Extract known regions
        x_known = x_1 * mask

        # Generate noise for unknown regions
        z_noise = torch.randn_like(x_1)

        # Construct conditional x_0
        x_0_cond = x_known + (1 - mask) * z_noise

        # Sample random time
        t = torch.rand(batch_size, device=device) * (1.0 - self.config.epsilon) + self.config.epsilon

        # Generate time indices for embedding
        t_idx = (t * (self.total_steps - 1)).long()

        # Calculate interpolated point using optimal transport path
        if self.config.use_optimal_transport:
            x_t = (1 - t.view(-1, 1, 1, 1)) * x_0_cond + t.view(-1, 1, 1, 1) * x_1
        else:
            # Gaussian path interpolation
            mu_t = self.mu_t(t)
            sigma_t = self.sigma_t(t)
            x_t = mu_t.view(-1, 1, 1, 1) * x_1 + sigma_t.view(-1, 1, 1, 1) * x_0_cond

        # Target velocity field (independent of time for OT)
        u_t_target = x_1 - x_0_cond

        return x_t, t_idx, x_known, u_t_target

    def compute_loss(self,
                     predicted_v: torch.Tensor,
                     target_u: torch.Tensor,
                     mask_unknown: torch.Tensor,
                     reduction: str = "mean") -> torch.Tensor:
        """
        Compute flow matching loss.

        Args:
            predicted_v: Predicted velocity field [B, C, H, W]
            target_u: Target velocity field [B, C, H, W]
            mask_unknown: Mask for unknown regions [B, C, H, W]
            reduction: Loss reduction method

        Returns:
            Loss value
        """
        # Apply mask to focus on unknown regions
        if mask_unknown is not None:
            predicted_v = predicted_v * mask_unknown
            target_u = target_u * mask_unknown

        # Select loss function
        if self.config.loss_type == "l2":
            loss = F.mse_loss(predicted_v, target_u, reduction='none')
        elif self.config.loss_type == "l1":
            loss = F.l1_loss(predicted_v, target_u, reduction='none')
        elif self.config.loss_type == "huber":
            loss = F.huber_loss(predicted_v, target_u, reduction='none', delta=1.0)
        else:
            raise ValueError(f"Unknown loss type: {self.config.loss_type}")

        # Apply reduction
        if reduction == "mean":
            return loss.mean()
        elif reduction == "sum":
            return loss.sum()
        elif reduction == "none":
            return loss
        else:
            raise ValueError(f"Unknown reduction: {reduction}")

    @torch.no_grad()
    def sample_ode(self,
                   initial_state: torch.Tensor,
                   mask: torch.Tensor,
                   x_known: torch.Tensor,
                   additional_conditions: Optional[List[torch.Tensor]] = None,
                   num_steps: Optional[int] = None,
                   method: str = "euler",
                   save_intermediate: bool = False) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Perform ODE-based sampling for inpainting.

        Args:
            initial_state: Initial noisy state [B, C, H, W]
            mask: Binary mask [B, C, H, W]
            x_known: Known values [B, C, H, W]
            additional_conditions: List of additional condition tensors
            num_steps: Number of ODE steps
            method: Integration method
            save_intermediate: Whether to save intermediate steps

        Returns:
            Tuple of (intermediate_steps, final_generated_image)
        """
        self.model.eval()

        device = initial_state.device
        num_steps = num_steps or self.config.total_time_steps

        # Initialize state
        x_t = initial_state.clone()

        # Store intermediate steps if requested
        intermediate_steps = []
        if save_intermediate:
            intermediate_steps.append(x_t.cpu())

        # Prepare conditions
        conditions = [mask, x_known]
        if additional_conditions is not None:
            conditions.extend(additional_conditions)

        # Generate time schedule
        time_schedule = self._generate_time_schedule(num_steps, device)

        # Perform ODE integration
        for step_idx, (t_current, dt) in enumerate(tqdm(zip(time_schedule[:-1],
                                                            torch.diff(time_schedule)),
                                                        desc="ODE Sampling")):

            # Convert continuous time to index
            t_idx = (t_current * (self.total_steps - 1)).long()

            # Predict velocity field
            v_pred = self.model(x_t, t_idx, *conditions)

            # Integrate using selected method
            if method == "euler":
                x_t = self._euler_step(x_t, v_pred, dt)
            elif method == "rk4":
                x_t = self._runge_kutta_step(x_t, t_current, dt, conditions)
            else:
                raise ValueError(f"Unknown integration method: {method}")

            # Apply known values constraint
            x_t = x_t * (1 - mask) + x_known

            # Save intermediate steps at key points
            if save_intermediate:
                if step_idx in [int(num_steps * 0.25),
                                int(num_steps * 0.5),
                                int(num_steps * 0.75),
                                num_steps - 1]:
                    intermediate_steps.append(x_t.cpu())

        # Clamp final output
        final_image = torch.clamp(x_t, 0.0, 1.0)

        return intermediate_steps, final_image

    def _euler_step(self, x: torch.Tensor, v: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Euler integration step."""
        return x + v * dt

    def _runge_kutta_step(self,
                          x: torch.Tensor,
                          t: torch.Tensor,
                          dt: torch.Tensor,
                          conditions: List[torch.Tensor]) -> torch.Tensor:
        """Fourth-order Runge-Kutta integration step."""
        t_idx = (t * (self.total_steps - 1)).long()

        # k1
        k1 = self.model(x, t_idx, *conditions)

        # k2
        x2 = x + 0.5 * dt * k1
        t2 = t + 0.5 * dt
        t2_idx = (t2 * (self.total_steps - 1)).long()
        k2 = self.model(x2, t2_idx, *conditions)

        # k3
        x3 = x + 0.5 * dt * k2
        t3 = t + 0.5 * dt
        t3_idx = (t3 * (self.total_steps - 1)).long()
        k3 = self.model(x3, t3_idx, *conditions)

        # k4
        x4 = x + dt * k3
        t4 = t + dt
        t4_idx = (t4 * (self.total_steps - 1)).long()
        k4 = self.model(x4, t4_idx, *conditions)

        # Combine
        return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    def _generate_time_schedule(self,
                                num_steps: int,
                                device: torch.device) -> torch.Tensor:
        """Generate time schedule for ODE integration."""
        if self.config.adaptive_step_size:
            # Adaptive step size based on curvature
            return self._adaptive_time_schedule(num_steps, device)
        else:
            # Uniform time steps
            return torch.linspace(self.config.epsilon, 1.0, num_steps, device=device)

    def _adaptive_time_schedule(self,
                                num_steps: int,
                                device: torch.device) -> torch.Tensor:
        """Generate adaptive time schedule based on estimated curvature."""
        # Start with uniform grid
        t_uniform = torch.linspace(self.config.epsilon, 1.0, num_steps, device=device)

        # Place more points near boundaries (where changes are rapid)
        alpha = 2.0  # Concentration parameter
        t_adapted = torch.sigmoid(alpha * (t_uniform - 0.5))
        t_adapted = (t_adapted - t_adapted[0]) / (t_adapted[-1] - t_adapted[0])

        return t_adapted

    def compute_grad_norm(self, parameters) -> torch.Tensor:
        """Compute gradient norm for monitoring."""
        total_norm = 0.0
        for p in parameters:
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        return total_norm ** 0.5

    def clip_gradients(self, parameters, max_norm: float = 1.0):
        """Clip gradients to prevent explosion."""
        torch.nn.utils.clip_grad_norm_(parameters, max_norm)