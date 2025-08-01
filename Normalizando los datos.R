library(tidyverse)
library(RcppRoll)
library(lubridate)
library(TTR)
library(tfdatasets)




datos <- datos_2_minutos

rm(datos_2_minutos)


# creando las columnas que necesito
datos_1 <- datos %>% mutate(dia = day(datos$fecha_hora_ISO),
                            mes = month(datos$fecha_hora_ISO),
                            ano = year(datos$fecha_hora_ISO),
                            minuto = minute(datos$fecha_hora_ISO),
                            hora = hour(datos$fecha_hora_ISO)) %>% 
  select(-c(tiempo_agrupado))

# creando el dia del ano
datos_1 <- datos_1 %>% mutate(dia_ano = yday(fecha_hora_ISO))

datos_1 <- datos_1 %>% mutate(hora = hora - 9)
datos_1$hora[datos_1$hora < 0] <- datos_1$hora[datos_1$hora < 0] + 24

datos_1 <- datos_1 %>% mutate(dia_ano_sin = sin(2 * pi * dia_ano / 365.25),
                              dia_ano_cos = cos(2 * pi * dia_ano / 365.25),
                              mes_sin = sin(2 * pi * mes / 12),
                              mes_cos = cos(2 * pi * mes / 12),
                              hora_sin = sin(2 * pi * hora / 24),
                              hora_cos = cos(2 * pi * hora / 24),
                              minuto_sin = sin(2 * pi * minuto / 60),
                              minuto_cos = cos(2 * pi * minuto / 60)) %>% 
  select(-c(dia_ano, dia, mes, minuto, hora, fecha_hora_ISO))

datos_2 <- datos_1 %>%
  mutate(
    RSI = TTR::RSI(Close, n = 14),
    ATR = TTR::ATR(.[, c("High", "Low", "Close")], n = 14)[, "atr"] # Seleccionamos solo la columna 'atr' del resultado
  )
# creando medias moviles
n_rows_200 <- 200
n_rows_50 <- 50
n_rows_20 <- 20

datos_3 <- datos_2 %>% 
  mutate(
    MA_200 = RcppRoll::roll_mean(Close, n = 200, align = "right", fill = NA),
    MA_50  = RcppRoll::roll_mean(Close, n = 50,  align = "right", fill = NA),
    MA_20  = RcppRoll::roll_mean(Close, n = 20,  align = "right", fill = NA)
  )

# Ahora, filtra los NAs. na.omit() es una forma segura de hacerlo.
datos_3 <- na.omit(datos_3)



############################################
# Normalizacion de los datos sin filtracion
############################################
df_limpio <- as.data.frame(datos_3)
df_limpio <- as.data.frame(lapply(df_limpio, as.numeric))

# Convertir a matriz
data_matrix <- as.matrix(df_limpio)

# 1. DIVIDIR LOS DATOS PRIMERO
n <- nrow(data_matrix)
train_end <- floor(n * 0.8)
val_end <- floor(n * 0.9)

train_data_raw <- data_matrix[1:train_end, ]
val_data_raw <- data_matrix[(train_end + 1):val_end, ]
test_data_raw <- data_matrix[(val_end + 1):n, ]

# 2. CALCULAR ESTADÍSTICAS SOLO DEL CONJUNTO DE ENTRENAMIENTO
# 'apply(X, 2, FUN)' aplica la función FUN a cada columna (margen 2) de X.
train_mean <- apply(train_data_raw, 2, mean)
train_std <- apply(train_data_raw, 2, sd)

# Guardar las estadísticas de la columna 'Close' por separado. Las necesitaremos
# para "des-normalizar" las predicciones y entenderlas en la escala original.
close_column_index <- as.numeric(which(colnames(train_data_raw) == "Close"))
close_mean <- train_mean[close_column_index]
close_std <- train_std[close_column_index]


# 3. NORMALIZAR LOS TRES CONJUNTOS USANDO LAS ESTADÍSTICAS DE ENTRENAMIENTO
# La función 'scale()' puede hacer esto directamente.
# Es importante notar que scale() devuelve una matriz.
train_data <- as.matrix(scale(train_data_raw, center = train_mean, scale = train_std))
val_data <- as.matrix(scale(val_data_raw, center = train_mean, scale = train_std))
test_data <- as.matrix(scale(test_data_raw, center = train_mean, scale = train_std))

np <- reticulate::import("numpy", convert = FALSE)

# Convertir una vez por conjunto
train_array <- np$array(train_data)
val_array   <- np$array(val_data)
test_array  <- np$array(test_data)




# Define la ruta completa del archivo donde guardarás los objetos
ruta_guardado <- "~/Proyectos/Mercado Financiero/datos_mercado.RData"

# Guarda los tres objetos en un solo archivo .RData
save(train_data, val_data, test_data, data_matrix, close_column_index, file = ruta_guardado)



remove(datos, datos_1, datos_2, datos_3, df_limpio, train_data_raw, val_data_raw, test_data_raw)