
library(tidyverse)
library(RcppRoll)
library(lubridate)
library(TTR)
library(tfdatasets)

load("~/Proyectos/Mercado Financiero/datos_mercado.RData")

# ===================================================================
# INICIO DEL BLOQUE A INSERTAR
# ===================================================================

# Parámetros (asegúrate de que estén definidos aquí)

TIMESTEPS <- 200L
PREDICTION_LENGTH <- 4L
BATCH_SIZE <- 1024L # Buena práctica hacerlo también aquí
EPOCHS <- 50L    # Aunque no se usa en shape, es buena práctica

np <- reticulate::import("numpy", convert = FALSE)

train_array <- np$array(train_data)
val_array   <- np$array(val_data)
test_array  <- np$array(test_data)


make_tf_dataset <- function(array_data, TIMESTEPS, PREDICTION_LENGTH, BATCH_SIZE, target_col_idx) {
  total_window <- TIMESTEPS + PREDICTION_LENGTH
  
  ds <- tensor_slices_dataset(array_data) %>%
    dataset_window(size = total_window, shift = 1, stride = 1, drop_remainder = TRUE) %>%
    dataset_interleave(
      function(window) window$batch(total_window),
      cycle_length = 31L,
    ) %>%
    dataset_map(function(window) {
      x <- window[1:TIMESTEPS, ]
      y <- window[(TIMESTEPS + 1):(TIMESTEPS + PREDICTION_LENGTH), target_col_idx]
      list(x, y)
    }, num_parallel_calls = 31L) %>%
    dataset_shuffle(buffer_size = 8192L) %>%
    dataset_batch(BATCH_SIZE, drop_remainder = TRUE) %>%
    dataset_cache() %>%
    dataset_repeat() %>% 
    dataset_prefetch(buffer_size = tf$data$AUTOTUNE)
  
  return(ds)
}

make_tf_dataset_test <- function(array_data, TIMESTEPS, PREDICTION_LENGTH, BATCH_SIZE, target_col_idx) {
  total_window <- TIMESTEPS + PREDICTION_LENGTH
  
  ds <- tensor_slices_dataset(array_data) %>%
    dataset_window(size = total_window, shift = 1, stride = 1, drop_remainder = TRUE) %>%
    dataset_interleave(
      function(window) window$batch(total_window),
      cycle_length = 31L,
    ) %>%
    dataset_map(function(window) {
      x <- window[1:TIMESTEPS, ]
      y <- window[(TIMESTEPS + 1):(TIMESTEPS + PREDICTION_LENGTH), target_col_idx]
      list(x, y)
    }, num_parallel_calls = 31L) %>%
    dataset_shuffle(buffer_size = 8192L) %>%
    dataset_batch(BATCH_SIZE, drop_remainder = TRUE) %>%
    dataset_cache() %>%
    dataset_prefetch(buffer_size = tf$data$AUTOTUNE)
  
  return(ds)
}


nrow(data) >= BATCH_SIZE + TIMESTEPS + PREDICTION_LENGTH
stopifnot(nrow(train_data) >= TIMESTEPS + PREDICTION_LENGTH + BATCH_SIZE)
stopifnot(nrow(val_data)   >= TIMESTEPS + PREDICTION_LENGTH + BATCH_SIZE)
stopifnot(nrow(test_data)  >= TIMESTEPS + PREDICTION_LENGTH + BATCH_SIZE)



train_ds <- make_tf_dataset(train_array, TIMESTEPS, PREDICTION_LENGTH, BATCH_SIZE, close_column_index)
val_ds   <- make_tf_dataset(val_array, TIMESTEPS, PREDICTION_LENGTH, BATCH_SIZE, close_column_index)
test_ds  <- make_tf_dataset_test(test_array, TIMESTEPS, PREDICTION_LENGTH, BATCH_SIZE, close_column_index)


# ===================================================================
# FIN DEL BLOQUE A INSERTAR
# ===================================================================
val_steps <- floor(nrow(val_data) / BATCH_SIZE)
cat(sprintf("Pasos de validación por época: %d\n", val_steps))


system.time({
  dataset_iterator <- as_iterator(train_ds)
  iter_next(dataset_iterator)
})

stopifnot(nrow(train_data) >= TIMESTEPS + PREDICTION_LENGTH + BATCH_SIZE)


library(tidyverse)
library(RcppRoll)
library(lubridate)
library(TTR)
library(tfdatasets)


# --- 4. Construcción del Modelo Complejo (VERSIÓN 2.0 APLICADA) ---

# Definir la forma de la entrada
input_shape <- c(TIMESTEPS, ncol(data_matrix))

# La entrada al modelo
inputs <- layer_input(shape = input_shape)

# --- Bloque 1: Bidireccional + Normalización ---
# Añadimos recurrent_dropout y normalizamos la salida
x <- inputs %>%
  layer_bidirectional(
    layer = layer_lstm(units = 128, return_sequences = TRUE, recurrent_dropout = 0.1)
  ) %>%
  layer_layer_normalization()

# --- Bloque 2: Bidireccional + Conexión Residual ---
# La entrada a este bloque es 'x'
lstm_out_2 <- x %>%
  layer_bidirectional(
    layer = layer_lstm(units = 128, return_sequences = TRUE, recurrent_dropout = 0.1)
  )

# Aplicar la conexión residual
x <- layer_add(c(x, lstm_out_2)) %>%
  layer_layer_normalization()

# --- Bloque 3: "Resumidor" Secuencial ---
# Esta capa reemplaza a GlobalMaxPooling1D.
# Procesa la secuencia completa y devuelve un solo vector de características.
x <- x %>%
  layer_lstm(units = 64, recurrent_dropout = 0.1) 

# --- Cabeza de Predicción (Output Head) ---
# Una cabeza densa más simple después del potente resumidor LSTM.
outputs <- x %>%
  layer_dropout(rate = 0.2) %>%
  layer_dense(units = 64, activation = "relu") %>%
  layer_dense(units = PREDICTION_LENGTH, activation = "linear")

# Crear el modelo final
model <- keras_model(inputs = inputs, outputs = outputs)

# Imprimir el resumen para verificar
summary(model)







# Usaremos un planificador de decaimiento exponencial
initial_learning_rate <- 5e-4 # Empezamos un poco más alto
decay_steps <- 1000
decay_rate <- 0.96

lr_schedule <- learning_rate_schedule_exponential_decay(
  initial_learning_rate = initial_learning_rate,
  decay_steps = decay_steps,
  decay_rate = decay_rate,
  staircase = TRUE
)

# Compilar el modelo
# Usamos AdamW y Mean Absolute Error (MAE) como función de pérdida
optimizer <- optimizer_adam_w(learning_rate = lr_schedule)
model %>% compile(
  optimizer = optimizer,
  loss = "mae",
  metrics = "mse" # Mean Squared Error como métrica adicional
)

# Imprimir el resumen del modelo para verificar la arquitectura
summary(model)


# --- 5. Entrenamiento del Modelo ---

# Callbacks para un entrenamiento profesional

# Guarda el mejor modelo basado en la pérdida de validación
callback_checkpoint <- callback_model_checkpoint(
  filepath = "best_model.keras", # El formato .keras es el recomendado
  save_best_only = TRUE,
  monitor = "val_loss",
  mode = "min"
)

# Detiene el entrenamiento si no hay mejora
callback_early_stopping <- callback_early_stopping(
  patience = 15,
  monitor = "val_loss",
  mode = "min",
  restore_best_weights = TRUE
)



# Entrenar el modelo
steps_per_epoch <- floor((nrow(train_data) - TIMESTEPS - PREDICTION_LENGTH + 1) / BATCH_SIZE)
validation_steps <- floor((nrow(val_data) - TIMESTEPS - PREDICTION_LENGTH + 1) / BATCH_SIZE)


history <- model %>% fit(
  train_ds,
  epochs = EPOCHS,
  steps_per_epoch = steps_per_epoch,
  validation_data = val_ds,
  validation_steps = validation_steps,
  callbacks = list(callback_checkpoint, callback_early_stopping)
)


# Graficar el historial de entrenamiento
plot(history)

# --- 6. Evaluación y Predicción ---

# Cargar el mejor modelo guardado
best_model <- load_model("/home/liam_bot/Proyectos/best_model.keras")

cat("\nEvaluando el modelo en el conjunto de prueba...\n")
evaluation <- best_model %>% evaluate(
  test_ds,
  verbose = 1
)


cat(sprintf("Pérdida (MAE) en prueba: %.6f\n", evaluation[["loss"]]))
cat(sprintf("Error Cuadrático Medio (MSE) en prueba: %.6f\n", evaluation[["mse"]]))

# Hacer una predicción de ejemplo

it <- as_iterator(test_ds)
batch <- iter_next(it)
sample_x_tensor <- batch[[1]][954,,,drop=FALSE]
sample_y_data   <- batch[[2]][954,]

prediction <- best_model %>% predict(sample_x_tensor)


# --- Impresión de Resultados Corregida ---

cat("\n--- Ejemplo de Predicción ---\n")

# Solución para el Error 1
dims <- dim(sample_x_tensor)
cat(sprintf("Forma de la entrada: (%d, %d, %d)\n", dims[1], dims[2], dims[3]))

# Solución para el Error 2
cat("Valores reales de las próximas", PREDICTION_LENGTH, "velas (Close):", as.numeric(sample_y_data), "\n")

# Esta línea ya estaba correcta
cat("Predicción para las próximas", PREDICTION_LENGTH, "velas (Close):", as.numeric(prediction), "\n")

