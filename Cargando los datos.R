library(tidyverse)
library(RcppRoll)
library(lubridate)
library(TTR)
library(tfdatasets)



load("~/Proyectos/Mercado Financiero/datos_combinados.RData")

head(datos)
class(datos$Local.time)

# limpiando las fechas
datos$fecha_hora_limpia <- sub("\\.\\d{3}\\sGMT\\+\\d{4}", "", datos$Local.time)

# convirtiendo las fechas a formato ISO
class(datos$fecha_hora_limpia)
datos$fecha_hora_ISO <- dmy_hms(datos$fecha_hora_limpia)

class(datos$fecha_hora_ISO)

# Asegurarse de que fecha_hora_ISO está redondeada al minuto para una agrupación limpia
datos$fecha_hora_ISO <- floor_date(datos$fecha_hora_ISO, "minute")

# Agrupar por intervalos de 2 minutos y crear las nuevas velas
datos_2_minutos <- datos %>%
  group_by(tiempo_agrupado = floor_date(fecha_hora_ISO, "2 minutes")) %>%
  summarise(
    Open = first(Open),
    High = max(High),
    Low = min(Low),
    Close = last(Close),
    Volume = sum(Volume),
    .groups = 'drop' 
  )

datos_2_minutos <- datos_2_minutos %>% mutate(fecha_hora_ISO = tiempo_agrupado)
