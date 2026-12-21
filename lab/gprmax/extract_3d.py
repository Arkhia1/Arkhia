import h5py

traces = []
for case in ("background_only", "empty_ball"):
    with h5py.File(f"{case}.out", "r") as file:
        step = file.attrs["dt"]
        traces.append(file["rxs/rx1/Ex"][()])

with open("empty_ball_ex.txt", "w") as output:
    output.write("# gprMax 3.1.7, background_only.in then empty_ball.in, Ex at the receiver\n")
    output.write(f"# step_s {float(step)!r} samples {len(traces[0])}\n")
    for trace in traces:
        output.write(" ".join(repr(float(v)) for v in trace) + "\n")
