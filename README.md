# mGIPsim

Metabolic simulator of 20 virtual patients with type 1 diabetes, supporting simulations of physical activity, meal intake, and insulin therapy.

- Efficient simulation (vectorized and JIT compiled)
- Modular architecture supporting different models and controllers
- Supported therapies: multiple daily injections, sensor-augmented pump therapy, and vanilla hybrid closed-loop control
- [Original documentation](https://illinoistech-itm.github.io/py-mgipsim/)

## Project Extension

This repository extends the existing VanillaMPC insulin controller with a rule-based safety wrapper as part of a bachelor's thesis.

The safety wrapper evaluates the patient's physiological state and the insulin delivery proposed by the controller. Potentially unsafe insulin actions can be limited or corrected before delivery.

Different wrapper configurations are used to investigate the influence of additional physiological context:

- **Baseline:** Blood glucose trends and insulin-on-board (IOB)
- **Meal:** Baseline with additional meal context
- **Activity:** Baseline with additional physical activity context
- **Meal + Activity:** Combined meal and physical activity context

The implementation also includes configurable insulin delivery faults and CSV logging for evaluating safety decisions and simulation outcomes.

## Requirements

- Python 3.12
- Install dependencies using:

```bash
pip install -r requirements.txt
```

## Usage

### Graphical User Interface

The simulation can be configured and executed through the Streamlit web interface.

Run locally using:

```bash
streamlit run interface_gui.py
```

![](static/gui.gif)

## Original Project

This work builds upon the open-source [mGIPsim project](https://github.com/illinoistech-itm/py-mgipsim).