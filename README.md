# Data Scientist (Academic Project) – Financial Time Series Prediction with Deep Learning

## Stock Price Modeling (AAPL) with Bidirectional LSTMs in R, TensorFlow, and Keras 3

I set myself the ambitious challenge of predicting short-term price movements for Apple (AAPL) stock, a notoriously complex problem in the field of financial time series. My goal was to apply cutting-edge Deep Learning techniques to determine if predictive patterns could be identified in high-frequency data (2-minute candles).

My work was structured into a complete pipeline, from raw data to a trained and evaluated model:
1. Data Engineering and Resampling: I started with raw tick data. My first task was data engineering: I processed and cleaned the timestamps and then aggregated the data to build a 2-minute candle time series. This step was critical to creating a consistent market representation suitable for analysis, transforming market noise into structured information units (OHLCV).
2. Advanced Feature Engineering: To enrich the model with context beyond price, I designed a set of complex features. This included standard market technical indicators such as RSI and ATR, as well as multiple moving averages (MAs) to capture trends at different time frames. In addition, to help the model understand temporality, I implemented cyclical coding (sine/cosine) for time variables (month, day, hour, minute), a sophisticated technique that represents the periodic nature of markets.
3. High-Performance Data Pipeline: To efficiently handle the large volume of sequential data, I designed and built a custom data pipeline using tfdatasets. This pipeline transforms the data into sliding windows (looking back 200 steps to predict 4 steps ahead), batches them, and uses optimization techniques such as caching and prefetching to maximize training performance and minimize CPU bottlenecks.
4. Model Architecture and Professional Training: I developed a Deep Learning model with a stacked Bidirectional LSTM architecture. The bidirectional nature allows the model to learn from patterns in both the past and future of a sequence, which is very powerful. To ensure stability and better gradient flow, I incorporated residual connections and Layer Normalization. Training was carried out using a professional-grade system that included an exponential learning rate planner, the AdamW optimizer, and a set of callbacks to stop training early (Early Stopping), save only the best model (ModelCheckpoint), and reduce the learning rate if performance stagnated.

The result is a robust time series forecasting system that not only demonstrates the feasibility of applying Deep Learning to financial data but also establishes a complete and professional workflow for addressing similar problems.

Demonstrated Achievements and Skills:
+ Developed a Deep Learning model for financial time series forecasting, addressing one of the most challenging problems in the field.
+ Designed and built a high-performance, low-memory data pipeline using tfdatasets, an essential advanced technical skill for large-scale Deep Learning projects.
+ Implemented a complex neural network architecture, including stacked bidirectional LSTMs, residual connections, and layer normalization, demonstrating a deep understanding of modern deep learning techniques.
+ Performed sophisticated feature engineering, incorporating both financial domain technical indicators (RSI, MA) and advanced cyclic coding techniques for time variables.
+ Managed a professional model lifecycle, including a training strategy with callbacks for Early Stopping, Model Checkpointing, and a dynamic learning rate planner.
+ Transformed raw market data (tick data) into a structured and clean time series (2-minute candles), demonstrating strong data engineering and preparation skills.
