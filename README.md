
# Build a Reinforcement Learning Trading Model

## Project Overview

This project implements a Reinforcement Learning trading agent using a Deep Q-Network (DQN). The goal is to understand the complete workflow required to build, train, and evaluate a simple reinforcement learning model for financial trading.

The project uses historical market data and technical indicators to create a simplified trading environment where an agent learns to make one of three actions at each time step: **hold**, **buy**, or **sell**.

This project is designed for educational purposes. The main objective is to understand how data preparation, state representation, DQN architecture, experience replay, training, and testing work together in a reinforcement learning trading pipeline. It is not intended to produce a production-ready or profitable trading system.

---

## Project Objectives

The main objectives of this project are:

- Load and inspect historical financial market data.
- Clean missing values in the dataset.
- Index the dataset by date.
- Plot cleaned Close price data.
- Create technical indicators using 20-day Bollinger Bands.
- Build a feature dataset using Close price, upper Bollinger Band, and lower Bollinger Band.
- Normalize all model input features using `StandardScaler`.
- Split the dataset into training and testing sets.
- Define a custom DQN model using Keras.
- Implement an epsilon-greedy action policy.
- Implement experience replay using the Bellman equation.
- Train the agent on historical data.
- Save a trained Keras model checkpoint.
- Load the trained model for testing.
- Evaluate the agent using a validation/test dataset.
- Visualize trading behavior and total gains.

---

## Dataset Description

The dataset contains historical financial market data with the following columns:

- `Date`
- `Open`
- `High`
- `Low`
- `Close`
- `Adj Close`
- `Volume`

The original OHLC market data was processed and reduced to the features required for the reinforcement learning model.

For this project, the final training features are:

- `Close`
- `upper_band`
- `lower_band`

These features represent the market state used by the DQN agent.

---

## Data Preparation

The data preparation workflow includes the following steps:

1. Load the market dataset.
2. Display the dataset as a DataFrame.
3. Convert the `Date` column to datetime format.
4. Set `Date` as the DataFrame index.
5. Check for missing values.
6. Apply forward fill to handle missing data.
7. Verify that missing values were resolved.
8. Plot the cleaned Close price data.
9. Filter the dataset to focus on the `Close` price.
10. Calculate 20-day Bollinger Bands.
11. Remove rows with missing Bollinger Band values.
12. Build the final feature dataset.
13. Normalize each feature using `StandardScaler`.
14. Split the dataset into training and testing sets.
15. Convert training and testing DataFrames into NumPy arrays for Keras.

---

## Cleaned Close Price

After missing values were handled using forward fill, the cleaned Close price was plotted to confirm that the data was ready for feature engineering.

![Cleaned Close Price Over Time](screenshot/Cleaned_Close_Price_Over_Time.png)

---

## Bollinger Bands

Bollinger Bands were calculated using a 20-day rolling window. They provide additional context about market volatility and price movement.

The Bollinger Bands were calculated as follows:

```text
Rolling Mean = 20-day moving average of Close price
Rolling Std = 20-day rolling standard deviation of Close price
Upper Band = Rolling Mean + 2 × Rolling Std
Lower Band = Rolling Mean - 2 × Rolling Std
```

The final model features were then selected as:

```python
dataset = close_data[['Close', 'upper_band', 'lower_band']]
```

![Close Price and Bollinger Bands](screenshot/Close_Price_and_Bollinger_Bands.png)

---

## Trading Behavior and Total Gains

The chart below shows the trading behavior produced by the agent, including buy and sell signals and the resulting total gains.

![Total Gains](screenshot/Total_Gains.png)

---

## Feature Engineering

The reinforcement learning model uses a simplified state representation based on three features:

| Feature | Description |
|---|---|
| `Close` | Closing price of the asset |
| `upper_band` | Upper 20-day Bollinger Band |
| `lower_band` | Lower 20-day Bollinger Band |

Each feature was normalized using `StandardScaler`. In the project notebook, a separate scaler was created for each feature and stored in `normlist` so that true price values could later be recovered using inverse transformation.

The normalized dataset was stored in:

```python
normed_dataset
```

---

## Train/Test Split

The dataset was split into two equal parts:

- First 50%: training data
- Second 50%: testing data

This ensures that the model trains on earlier market data and is evaluated on later unseen market data.

The resulting DataFrames were:

```python
train_df
test_df
```

These were then converted into NumPy arrays:

```python
X_train
X_test
```

The feature indexes were tracked with:

```python
idx_close
idx_bb_upper
idx_bb_lower
```

This made it easier to recover true Close price and Bollinger Band values during training and testing.

---

## Reinforcement Learning Design

The project uses a simplified reinforcement learning setup.

### Action Space

The agent can choose one of three actions:

| Action | Meaning |
|---|---|
| `0` | Hold |
| `1` | Buy |
| `2` | Sell |

### State Representation

The state representation is based on the selected market features:

```text
Close
Upper Bollinger Band
Lower Bollinger Band
```

The helper function `get_state()` returns the state at a given time step and applies the sigmoid function to the state values.

---

## Deep Q-Network Model

A custom DQN model was implemented using Keras.

The model architecture includes:

- Input layer based on the state size.
- Dense hidden layer with ReLU activation.
- Second Dense hidden layer with ReLU activation.
- Output layer with one Q-value for each possible action.
- Mean Squared Error loss function.
- Adam optimizer.

The output of the model represents the predicted Q-values for:

```text
Hold, Buy, Sell
```

---

## Agent Implementation

The custom `Agent` class includes the main components required for Deep Q-Learning:

- Trading inventory.
- Replay memory using `deque`.
- Epsilon-greedy action selection.
- Q-value prediction.
- Model fitting.
- Experience replay.
- Epsilon decay.
- Model loading for testing mode.

Key hyperparameters used by the agent include:

```python
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
```

---

## Epsilon-Greedy Policy

The agent uses an epsilon-greedy policy to balance exploration and exploitation.

During training:

- With probability `epsilon`, the agent selects a random action.
- With probability `1 - epsilon`, the agent selects the action with the highest predicted Q-value.

During testing:

- The agent uses the trained model to select the action with the highest Q-value.

---

## Experience Replay

The agent stores experiences in memory using the following structure:

```text
(state, action, reward, next_state, done)
```

During replay, the agent updates Q-values using the Bellman equation:

```text
target Q-value = reward + gamma × max(Q(next_state))
```

This allows the DQN model to learn from previous trading decisions.

---

## Training Process

The training loop performs the following operations:

1. Initialize the first state.
2. Select an action using the agent policy.
3. Move to the next state.
4. Calculate reward.
5. Store the experience in replay memory.
6. Run experience replay when enough memory is available.
7. Track buy and sell actions.
8. Track total profit, total winners, and total losers.
9. Plot trading behavior for the episode.
10. Plot DQN model loss.
11. Save the trained model checkpoint.

The model was saved using the Keras `.keras` format, for example:

```text
model_ep0.keras
```

---

## Testing and Evaluation

During testing, the trained model is loaded from a saved checkpoint. The agent then runs through the test dataset and makes trading decisions using the learned Q-values.

The testing process tracks:

- Buy signals.
- Sell signals.
- Trade profit.
- Total profit.
- Final trading behavior visualization.

---



## Results and Observations

This project successfully demonstrates the full workflow required to build a reinforcement learning trading model.

Key observations:

- Missing values were handled before model training.
- The Close price was used as the main market signal.
- Bollinger Bands were added as technical indicators.
- Features were normalized before being passed into the neural network.
- A custom DQN architecture was implemented using Keras.
- The agent used epsilon-greedy exploration during training.
- Experience replay was used to update Q-values.
- The trained model was saved and reused during testing.
- Buy and sell decisions were visualized on the test dataset.

The project focuses on understanding the reinforcement learning pipeline rather than optimizing financial performance.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- Reinforcement Learning
- Deep Q-Networks
- Jupyter Notebook

---

## Project Structure

```text
Learning_Trading_Model/
│
├── README.md
├── screenshot/
│   ├── Cleaned_Close_Price_Over_Time.png
│   ├── Close_Price_and_Bollinger_Bands.png
│   └── Total_Gains.png
│
├── *.ipynb
└── other project files
```

---

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/your-username/your-repository-name.git
```

2. Navigate into the project folder:

```bash
cd your-repository-name
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Open the notebook:

```bash
jupyter notebook
```

5. Run the notebook cells in order.

---

## Future Improvements

Potential improvements include:

- Training for more episodes.
- Testing different reward functions.
- Adding additional technical indicators.
- Using a larger dataset.
- Implementing a more realistic backtesting framework.
- Adding stop-loss and take-profit logic.
- Comparing the DQN agent against a buy-and-hold baseline.
- Optimizing hyperparameters such as learning rate, gamma, epsilon decay, and batch size.

---

## Disclaimer

This project is for educational purposes only. It is not financial advice and should not be used as a real trading system without further validation, risk management, and domain-specific review.

---

## Author

**Jose Luis Lazaro Contreras**

Project developed as part of a reinforcement learning trading model exercise.
