murphy_scores <- function(forecasts, alphas, limits = NULL) {
  if (!is.null(limits) &&
      (!is.numeric(limits) || length(limits) != 2 ||
       any(!is.finite(limits)) || limits[1] >= limits[2])) {
    stop("limits must be NULL or two finite numbers in increasing order")
  }

  quantile_cols <- paste0("q", alphas)
  threshold_range <- if (is.null(limits)) {
    range(c(forecasts$actual, unlist(forecasts[quantile_cols])), na.rm = TRUE)
  } else {
    limits
  }
  thresholds <- seq(threshold_range[1], threshold_range[2], length.out = 101)

  bind_rows(lapply(split(forecasts, forecasts$model), function(model_forecasts) {
    quantiles <- as.matrix(model_forecasts[, quantile_cols])
    scores <- vapply(thresholds, function(theta) {
      outcome_below <- as.numeric(model_forecasts$actual <= theta)
      forecast_below <- quantiles <= theta
      mean(2 * outer(outcome_below, alphas, "-") *
             (outcome_below - forecast_below))
    }, numeric(1))

    tibble(model = model_forecasts$model[1], threshold = thresholds, score = scores)
  }))
}

plot_murphy <- function(murphy_data, indicator, horizon, countries, limits = NULL) {
  ggplot(murphy_data, aes(threshold, score, color = model)) +
    geom_line(linewidth = 0.7) +
    coord_cartesian(xlim = limits) +
    labs(
      x = "threshold", y = "mean elementary WIS",
      title = paste0(
        "Murphy diagram - ", indicator, " - horizon ", horizon,
        " - ", paste(countries, collapse = ", ")
      ),
      color = "model"
    ) +
    plot_theme()
}
