"""
Particle Swarm Optimization (PSO) for Sprint Effort Estimation
==============================================================
Optimizes weights for the estimation model: Ê = w₁·SP + w₂·V + w₃·S + w₄·C

PSO Parameters:
- Swarm size: 30 particles
- Iterations: 100
- Inertia weight (w): 0.7
- Cognitive coefficient (c1): 1.5
- Social coefficient (c2): 1.5
"""

import numpy as np
from typing import Tuple, List


class Particle:
    """Represents a single particle in the swarm."""
    
    def __init__(self, n_dimensions: int, bounds: Tuple[float, float]):
        """
        Initialize particle with random position and velocity.
        
        Args:
            n_dimensions: Number of weights to optimize (4 for our model)
            bounds: (min, max) bounds for weight values
        """
        self.position = np.random.uniform(bounds[0], bounds[1], n_dimensions)
        self.velocity = np.random.uniform(-1, 1, n_dimensions)
        self.best_position = self.position.copy()
        self.best_fitness = float('inf')
        self.fitness = float('inf')


class PSOOptimizer:
    """Particle Swarm Optimization for weight optimization."""
    
    def __init__(
        self,
        n_particles: int = 30,
        n_iterations: int = 100,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        bounds: Tuple[float, float] = (-5.0, 5.0),
        verbose: bool = True
    ):
        """
        Initialize PSO optimizer.
        
        Args:
            n_particles: Number of particles in swarm
            n_iterations: Number of optimization iterations
            w: Inertia weight
            c1: Cognitive coefficient (personal best)
            c2: Social coefficient (global best)
            bounds: Weight bounds (min, max)
            verbose: Print progress
        """
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.bounds = bounds
        self.verbose = verbose
        
        self.global_best_position = None
        self.global_best_fitness = float('inf')
        self.fitness_history = []
        
    def _calculate_fitness(self, weights: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate fitness (RMSE) for given weights.
        
        Args:
            weights: Weight vector [w1, w2, w3, w4]
            X: Feature matrix [SP, V, S, C]
            y: Actual effort values
            
        Returns:
            RMSE (lower is better)
        """
        # Prediction: Ê = w₁·SP + w₂·V + w₃·S + w₄·C
        predictions = np.dot(X, weights)
        
        # RMSE
        mse = np.mean((predictions - y) ** 2)
        rmse = np.sqrt(mse)
        
        return rmse
    
    def optimize(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, List[float]]:
        """
        Run PSO optimization to find best weights.
        
        Args:
            X_train: Training features [n_samples, 4]
            y_train: Training targets [n_samples]
            
        Returns:
            best_weights, fitness_history
        """
        n_dimensions = X_train.shape[1]  # Should be 4
        
        # Initialize swarm
        swarm = [Particle(n_dimensions, self.bounds) for _ in range(self.n_particles)]
        
        if self.verbose:
            print("=" * 60)
            print("🐝 PSO Optimization Started")
            print("=" * 60)
            print(f"Particles: {self.n_particles}")
            print(f"Iterations: {self.n_iterations}")
            print(f"Dimensions: {n_dimensions}")
            print("=" * 60)
        
        # Optimization loop
        for iteration in range(self.n_iterations):
            for particle in swarm:
                # Calculate fitness
                particle.fitness = self._calculate_fitness(particle.position, X_train, y_train)
                
                # Update personal best
                if particle.fitness < particle.best_fitness:
                    particle.best_fitness = particle.fitness
                    particle.best_position = particle.position.copy()
                
                # Update global best
                if particle.fitness < self.global_best_fitness:
                    self.global_best_fitness = particle.fitness
                    self.global_best_position = particle.position.copy()
            
            # Update velocities and positions
            for particle in swarm:
                r1 = np.random.random(n_dimensions)
                r2 = np.random.random(n_dimensions)
                
                # Velocity update
                cognitive = self.c1 * r1 * (particle.best_position - particle.position)
                social = self.c2 * r2 * (self.global_best_position - particle.position)
                particle.velocity = self.w * particle.velocity + cognitive + social
                
                # Position update
                particle.position = particle.position + particle.velocity
                
                # Enforce bounds
                particle.position = np.clip(particle.position, self.bounds[0], self.bounds[1])
            
            # Record fitness history
            self.fitness_history.append(self.global_best_fitness)
            
            # Print progress
            if self.verbose and (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}/{self.n_iterations} | Best RMSE: {self.global_best_fitness:.4f}")
        
        if self.verbose:
            print("=" * 60)
            print("✅ PSO Optimization Complete!")
            print(f"🎯 Best RMSE: {self.global_best_fitness:.4f}")
            print(f"⚖️  Optimized Weights: {self.global_best_position}")
            print("=" * 60)
        
        return self.global_best_position, self.fitness_history
    
    def predict(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """
        Make predictions using optimized weights.
        
        Args:
            X: Feature matrix
            weights: Optimized weights
            
        Returns:
            Predictions
        """
        return np.dot(X, weights)


def main():
    """Test PSO optimizer with dummy data."""
    print("Testing PSO Optimizer...")
    
    # Create dummy data
    np.random.seed(42)
    X_train = np.random.randn(100, 4)
    y_train = np.random.randn(100) * 50 + 100
    
    # Initialize and run PSO
    pso = PSOOptimizer(n_particles=20, n_iterations=50, verbose=True)
    best_weights, history = pso.optimize(X_train, y_train)
    
    print(f"\n✅ Test successful!")
    print(f"Best weights: {best_weights}")


if __name__ == "__main__":
    main()
