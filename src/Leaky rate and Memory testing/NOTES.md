# Experiment notes

- Configuration defaults were fixed before collecting experiment results.
- Training budget: 12 episodes per robot, controller, and leak/memory pair
  (six population candidates over two generations). Each record logs this budget.
- Installed versions: Python 3.12.10, gymnasium 1.4.0, mujoco 3.16.0,
  numpy 2.2.6.
- All required runtime packages were already installed; none were downloaded.
- The unrelated pre-existing worktree deletions were left unstaged.
