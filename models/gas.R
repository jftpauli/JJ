# GAS forecasts - step 1: read settings from config.toml
library(RcppTOML)

# Set this to the project root (the folder containing config.toml)
project_root <- "C:/Users/juliu/Documents/Forschung/JJ"

config <- parseTOML(file.path(project_root, "config.toml"))

countries           <- config$COUNTRIES
indicators          <- config$INDICATORS
lookback            <- config$LOOKBACK
n_samples           <- config$N_SAMPLES
horizons            <- config$FORECAST_HORIZONS
quantiles           <- config$QUANTILES
forecast_start_date <- as.Date(config$FORECAST_START_DATE)
results_path        <- file.path(project_root, config$RESULTS_PATH)
fci_column          <- config$FCI_COLUMN
data_paths          <- lapply(config$DATA_PATHS, function(p) file.path(project_root, p))


# GAS step 2: fixed basic specification, GAS(1,1) (score and autoregressive
# order 1, the defaults of gasmodel::gas) with a Student-t conditional distribution
library(gasmodel)
 
distr <- "t"
p     <- 1
q     <- 1

# Set to TRUE for a quick test run with fewer simulated paths
test_run <- TRUE
if (test_run) n_samples <- 100

progress_bar <- function(total) utils::txtProgressBar(min = 0, max = max(total, 1), style = 3)


# GAS step 3: rolling-origin forecasts
set.seed(1)
dir.create(results_path, showWarnings = FALSE, recursive = TRUE)

quantile_cols <- paste0("q", quantiles)
max_h <- max(horizons)

# Quantiles of horizon h from gas_forecast's y_ahead_quant, whatever its layout
horizon_quantiles <- function(q_array, h, n_ahead = max_h) {
  d <- dim(q_array)
  if (length(d) == 3) q_array <- q_array[, 1, ]   # drop the series dimension
  if (is.null(dim(q_array))) q_array <- matrix(q_array, nrow = 1)
  if (nrow(q_array) == n_ahead) as.numeric(q_array[h, ]) else as.numeric(q_array[, h])
}

for (indicator in indicators) {

  panel <- read.csv(data_paths[[indicator]], check.names = FALSE)
  panel$TIME_PERIOD <- as.Date(panel$TIME_PERIOD)

  country_results <- list()

  for (country in countries) {

    keep   <- !is.na(panel[[country]])
    dates  <- panel$TIME_PERIOD[keep]
    values <- panel[[country]][keep]
    n      <- length(values)

    origins <- which(dates >= forecast_start_date)

    # One fit and simulation per origin, on the last `lookback` observations up to it
    cat(sprintf("%s %s\n", indicator, country))
    pb <- progress_bar(length(origins))
    forecasts <- list()
    for (i in origins) {
      setTxtProgressBar(pb, match(i, origins))
      if (i + min(horizons) > n) next

      fit <- tryCatch(
        gas(y = values[max(1, i - lookback + 1):i], distr = distr, p = p, q = q),
        error = function(e) NULL
      )
      if (is.null(fit)) {
        warning(sprintf("%s %s: fit failed at %s", indicator, country, dates[i]))
        next
      }

      sim <- gas_forecast(
        gas_object = fit,
        method     = "simulated_paths",
        t_ahead    = max_h,
        rep_ahead  = n_samples,
        quant      = quantiles
      )
      forecasts[[as.character(i)]] <- sim$forecast$y_ahead_quant
    }

    # Same layout as the Python models: all origins for one horizon, then the next
    rows <- list()
    for (h in horizons) {
      for (i in origins) {
        key_i <- as.character(i)
        if (i + h > n || is.null(forecasts[[key_i]])) next

        row <- data.frame(country = country, origin = dates[i])
        row[quantile_cols] <- as.list(horizon_quantiles(forecasts[[key_i]], h))
        row$horizon <- h
        row$actual  <- values[i + h]
        rows[[length(rows) + 1]] <- row
      }
    }
    if (length(rows) > 0) country_results[[country]] <- do.call(rbind, rows)
    close(pb)
  }

  out <- do.call(rbind, country_results)
  out_path <- file.path(results_path, sprintf("gas_%s_forecasts.csv", indicator))
  write.csv(out, out_path, row.names = FALSE)
  cat("saved", out_path, "\n")
}


# GAS step 4: multivariate forecasts (USA only), same layout as run_multivariate.py
# Covariates are past-only: y_t is regressed on x_{t-h}, so the regressors needed
# over the forecast horizon are the h most recent observed rows. Each horizon
# therefore has its own fit. Same GAS(1,1) specification as the univariate run.
mv_country <- "USA"
mv_path    <- file.path(results_path, "multivariate")
dir.create(mv_path, showWarnings = FALSE, recursive = TRUE)

fci <- read.csv(data_paths$fci, check.names = FALSE)
fci <- fci[fci$iso_alpha3 == "USA", c("date", fci_column)]
fci$date <- as.Date(fci$date, format = "%m/%d/%Y")

us_cov <- read.csv(file.path(project_root, "data", "monthly_covariates.csv"))
us_cov <- us_cov[us_cov$region == "US", ]
us_cov$date <- as.Date(us_cov$date)

cpi_covariates <- c(fci_column, "longtermexpectation", "unemployment", "import_price_index")

# Last observation carried forward (past-only); leading NAs stay NA
locf <- function(v) {
  for (j in seq_along(v)[-1]) if (is.na(v[j])) v[j] <- v[j - 1]
  v
}

for (indicator in indicators) {

  panel <- read.csv(data_paths[[indicator]], check.names = FALSE)
  panel$TIME_PERIOD <- as.Date(panel$TIME_PERIOD)

  keep   <- !is.na(panel[[mv_country]])
  dates  <- panel$TIME_PERIOD[keep]
  values <- panel[[mv_country]][keep]
  n      <- length(values)

  x_all <- data.frame(fci[match(dates, fci$date), fci_column, drop = FALSE])
  names(x_all) <- fci_column
  if (indicator == "cpi") {
    for (cn in cpi_covariates[-1]) x_all[[cn]] <- us_cov[[cn]][match(dates, us_cov$date)]
  }
  x_all <- as.matrix(x_all)

  origins <- which(dates >= forecast_start_date)
  forecasts <- list()

  cat(sprintf("%s %s multivariate\n", indicator, mv_country))
  pb <- progress_bar(length(horizons) * length(origins))
  step <- 0
  for (h in horizons) {
    for (i in origins) {
      step <- step + 1
      setTxtProgressBar(pb, step)
      if (i + h > n) next

      idx <- max(1, i - lookback + 1):i
      yw  <- values[idx]
      xw  <- apply(x_all[idx, , drop = FALSE], 2, locf)

      first <- which(rowSums(is.na(xw)) == 0)[1]   # first row with every covariate observed
      if (is.na(first)) next
      yw <- yw[first:length(yw)]
      xw <- xw[first:nrow(xw), , drop = FALSE]
      m  <- length(yw)
      if (m <= h + 10) next

      xs <- scale(xw)
      xs[is.nan(xs)] <- 0   # constant covariate in the window

      fit <- tryCatch(
        gas(y = yw[(h + 1):m], x = xs[1:(m - h), , drop = FALSE],
            distr = distr, p = p, q = q),
        error = function(e) NULL
      )
      if (is.null(fit)) {
        warning(sprintf("%s %s h=%d: multivariate fit failed at %s", indicator, mv_country, h, dates[i]))
        next
      }

      sim <- tryCatch(
        gas_forecast(
          gas_object = fit,
          method     = "simulated_paths",
          x_ahead    = xs[(m - h + 1):m, , drop = FALSE],
          t_ahead    = h,
          rep_ahead  = n_samples,
          quant      = quantiles
        ),
        error = function(e) NULL
      )
      if (is.null(sim)) {
        warning(sprintf("%s %s h=%d: multivariate forecast failed at %s", indicator, mv_country, h, dates[i]))
        next
      }
      forecasts[[paste(h, i)]] <- horizon_quantiles(sim$forecast$y_ahead_quant, h, n_ahead = h)
    }
  }
  close(pb)

  rows <- list()
  for (h in horizons) {
    for (i in origins) {
      f <- forecasts[[paste(h, i)]]
      if (i + h > n || is.null(f)) next

      row <- data.frame(country = mv_country, origin = dates[i])
      row[quantile_cols] <- as.list(f)
      row$horizon <- h
      row$actual  <- values[i + h]
      rows[[length(rows) + 1]] <- row
    }
  }

  out <- do.call(rbind, rows)
  out_path <- file.path(mv_path, sprintf("gas_%s_forecasts.csv", indicator))
  write.csv(out, out_path, row.names = FALSE)
  cat("saved", out_path, "\n")
}
