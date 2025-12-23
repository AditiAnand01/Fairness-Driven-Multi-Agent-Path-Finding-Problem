import matplotlib.pyplot as plt

def visualize_paths(grid, agents, joint_plan, save_path=None):
    """
    Visualize agent paths through cell centers, with visible grid boundaries.
    """
    h, w = len(grid), len(grid[0])
    fig, ax = plt.subplots(figsize=(w / 2, h / 2))

    # Draw grid cells 
    for y in range(h):
        for x in range(w):
            color = 'black' if grid[y][x] != '.' else 'white'
            rect = plt.Rectangle(
                (x, h - y - 1), 1, 1,
                facecolor=color,
                edgecolor='gray',
                linewidth=0.5
            )
            ax.add_patch(rect)

    # Draw paths 
    colors = plt.cm.tab10.colors
    for i, path in enumerate(joint_plan):
        xs = [p[0] + 0.5 for p in path]  
        ys = [h - 1 - p[1] + 0.5 for p in path]

        ax.plot(xs, ys, color=colors[i % len(colors)], linewidth=2, label=f"Agent {agents[i].id}")

        # Start and goal markers
        sx, sy = agents[i].start
        gx, gy = agents[i].goal
        ax.plot(sx + 0.5, h - 1 - sy + 0.5, 'o', color=colors[i % len(colors)], markersize=6)
        ax.plot(gx + 0.5, h - 1 - gy + 0.5, 'X', color=colors[i % len(colors)], markersize=7)

    # Set grid and appearance
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_xticks(range(w + 1))
    ax.set_yticks(range(h + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_aspect('equal')
    ax.grid(True, which='both', color='lightgray', linewidth=0.5)

    ax.legend(loc='upper right', fontsize='small')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    plt.close()




def visualize_paths_time(grid, agents, joint_plan, save_path=None):
    """
    Visualize agent paths through cell centers with timestep numbers.
    Agents may occupy the same cell at different times; numbers show order.
    """
    h, w = len(grid), len(grid[0])
    fig, ax = plt.subplots(figsize=(w/2, h/2))

    # Draw grid cells
    for row in range(h):
        for col in range(w):
            color = 'black' if grid[row][col] != '.' else 'white'
            rect = plt.Rectangle(
                (col, h - row - 1), 1, 1,
                facecolor=color,
                edgecolor='gray',
                linewidth=0.5
            )
            ax.add_patch(rect)

    colors = plt.cm.tab10.colors

    # Draw agent paths
    for i, path in enumerate(joint_plan):
        xs = [p[1] + 0.5 for p in path]  
        ys = [h - p[0] - 0.5 for p in path]  

        # Draw paths
        ax.plot(xs, ys, color=colors[i % len(colors)], linewidth=2)

        # Draw timestep numbers at cell centers
        for t, (row, col) in enumerate(path):
            cx = col + 0.5
            cy = h - row - 0.5
            ax.text(cx, cy, str(t), color='white', fontsize=6, ha='center', va='center',
                    bbox=dict(facecolor=colors[i % len(colors)], edgecolor='none', boxstyle='circle,pad=0.1'))

        # Draw start and goal markers
        sr, sc = agents[i].start
        gr, gc = agents[i].goal
        ax.plot(sc + 0.5, h - sr - 0.5, 'o', color=colors[i % len(colors)], markersize=6)
        ax.plot(gc + 0.5, h - gr - 0.5, 'X', color=colors[i % len(colors)], markersize=7)

    # Set grid and appearance
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    ax.grid(True, color='lightgray', linewidth=0.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    plt.close()

