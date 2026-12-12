grid = [[0] * 9 for _ in range(9)]

with open("values.txt") as f:
    for line in f:
        var, val = map(int, line.split())
        if 1 <= var <= 729 and val == 1:
            r = (var - 1) // 81
            c = ((var - 1) // 9) % 9
            d = (var - 1) % 9 + 1
            grid[r][c] = d

for row in grid:
    print(" ".join(map(str, row)))