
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
    dataset_window(size = total_window, shift = 1, stride = 1) %>%
    dataset_interleave(
      function(window) window$batch(total_window),
      cycle_length = tf$data$AUTOTUNE,
    ) %>%
    dataset_map(function(window) {
      x <- window[1:TIMESTEPS, ]
      y <- window[(TIMESTEPS + 1):(TIMESTEPS + PREDICTION_LENGTH), target_col_idx]
      list(x, y)
    }, num_parallel_calls = tf$data$AUTOTUNE) %>%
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
test_ds  <- make_tf_dataset(test_array, TIMESTEPS, PREDICTION_LENGTH, BATCH_SIZE, close_column_index)


# ===================================================================
# FIN DEL BLOQUE A INSERTAR
# ===================================================================
val_steps <- ceiling(nrow(val_data) / BATCH_SIZE)
cat(sprintf("Pasos de validación por época: %d\n", val_steps))


system.time({
  dataset_iterator <- as_iterator(train_ds)
  iter_next(dataset_iterator)
})

stopifnot(nrow(train_data) >= TIMESTEPS + PREDICTION_LENGTH + BATCH_SIZE)

