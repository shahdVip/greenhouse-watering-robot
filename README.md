# Greenhouse Watering Robot

A desktop app with two parts.

1. **Perceptron.** Learns from sensor readings (soil moisture, air temperature, hours since watering) whether a bed needs water. It reports accuracy, MSE, a confusion matrix and a learning curve.
2. **Route planner.** Takes the beds the perceptron marks as Water and finds a short walking route for the robot with simulated annealing.

Results on the included data (800 training rows, 200 test rows): test accuracy 97.5%, test MSE 0.100, confusion matrix TP 100, FN 0, FP 5, TN 95. Training keeps the weights from epoch 54 of 200.

## Run

```
pip install -r requirements.txt
python app.py            # styled UI (default)
python app.py --plain    # plain ttk UI, no customtkinter needed
python -m unittest -v test_project
```

Python 3.10 or newer with tkinter is required. The CSV files must stay next to `app.py`.

## Files

| File | Purpose |
|---|---|
| perceptron.py | Scaling, CSV loading, perceptron with pocket rule and epoch history |
| metrics.py | MSE, confusion matrix, precision, recall, specificity, F1 |
| annealing.py | Route distance and simulated annealing |
| core.py | Settings parsing, presets, example beds, the Session object used by both UIs |
| plots.py | Route map, convergence chart, learning curve |
| ui_styled.py, theme.py, icons.py | Styled interface (customtkinter) |
| ui_plain.py | Plain interface (ttk) |
| app.py | Launcher |
| test_project.py | 21 unit tests |
| docs/task.pdf | The original task description |

The design is separate from the logic. To drop the styled UI, delete `ui_styled.py`, `theme.py` and `icons.py`, and the app uses the plain one.

## Notes

- Training starts from zero weights, so every run is identical. The **Random start** switch draws a new random starting point on each run.
- The task gave no bed coordinates, so the four example beds are editable defaults.
- Iterations (default 5000) is a fourth annealing setting that I added.
