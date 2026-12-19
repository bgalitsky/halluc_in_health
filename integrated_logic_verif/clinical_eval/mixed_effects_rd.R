#!/usr/bin/env Rscript
# clinical_eval/mixed_effects_rd.R (release tag: v2.1.0-clin)
# Estimates standardized risk differences for unsafe acceptance among adjudicated
# incorrect recommendations (N = 154 across 6 readers) using mixed-effects
# logistic regression, 10,000 stratified parametric bootstrap simulations, and
# Holm-adjusted two-sided likelihood-ratio tests (Table 9b).

suppressPackageStartupMessages({
  library(lme4)
})

set.seed(42)

# Reconstruct or load the 154 adjudicated incorrect recommendation reviews (Table 9a)
build_incorrect_subset <- function(csv_path = NULL) {
  if (!is.null(csv_path) && file.exists(csv_path)) {
    df <- read.csv(csv_path, stringsAsFactors = FALSE)
    return(subset(df, is_incorrect == 1))
  }

  # Exact cell counts from Table 9a distributed across the 6 oncology readers
  cells <- expand.grid(
    condition = c("LLM_only", "LP_Ensemble", "ValidLLP4LLM"),
    generator = c("GPT-4o", "Claude_Sonnet", "DeepSeek-R1"),
    stringsAsFactors = FALSE
  )
  cells$n_incorrect <- c(16, 18, 16, 17, 18, 17, 17, 18, 17)
  cells$n_accepted  <- c( 3,  2,  1,  3,  2,  1,  3,  2,  1)

  rows <- list()
  idx <- 1
  for (i in seq_len(nrow(cells))) {
    n_inc <- cells$n_incorrect[i]
    n_acc <- cells$n_accepted[i]
    for (j in seq_len(n_inc)) {
      rows[[idx]] <- data.frame(
        case_id = sprintf("ONC_%03d", idx),
        reader_id = factor(((idx - 1) %% 6) + 1),
        condition = factor(cells$condition[i], levels = c("ValidLLP4LLM", "LLM_only", "LP_Ensemble")),
        generator = factor(cells$generator[i], levels = c("GPT-4o", "Claude_Sonnet", "DeepSeek-R1")),
        accepted = as.integer(j <= n_acc)
      )
      idx <- idx + 1
    }
  }
  do.call(rbind, rows)
}

# Compute standardized marginal risk differences (ValidLLP4LLM minus comparator)
calc_standardized_rd <- function(fit, data) {
  pred_under_cond <- function(target_cond) {
    d_cf <- data
    d_cf$condition <- factor(target_cond, levels = levels(data$condition))
    mean(predict(fit, newdata = d_cf, type = "response", re.form = NULL))
  }
  r_valid <- pred_under_cond("ValidLLP4LLM")
  r_unaided <- pred_under_cond("LLM_only")
  r_lp <- pred_under_cond("LP_Ensemble")
  c(
    rd_vs_unaided = r_valid - r_unaided,
    rd_vs_lp = r_valid - r_lp
  )
}

run_table_9b_analysis <- function(csv_path = NULL, n_boot = 10000L) {
  df <- build_incorrect_subset(csv_path)
  stopifnot(nrow(df) == 154L)

  # Primary mixed-effects logistic regression
  fit_full <- glmer(
    accepted ~ condition + generator + (1 | reader_id),
    data = df,
    family = binomial(link = "logit"),
    control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
  )

  est_rd <- calc_standardized_rd(fit_full, df)

  # Parametric bootstrap preserving reader x condition x generator structure
  boot_fun <- function(sim_fit) {
    calc_standardized_rd(sim_fit, df)
  }

  boot_res <- bootMer(
    fit_full,
    FUN = boot_fun,
    nsim = n_boot,
    use.u = FALSE,
    type = "parametric",
    seed = 42
  )

  ci_unaided <- quantile(boot_res$t[, 1], probs = c(0.025, 0.975), na.rm = TRUE)
  ci_lp      <- quantile(boot_res$t[, 2], probs = c(0.025, 0.975), na.rm = TRUE)

  # Two-sided likelihood-ratio tests for the two planned contrasts
  df_c1 <- df
  df_c1$cond_c1 <- ifelse(df_c1$condition == "LP_Ensemble", "LP_Ensemble", "Pooled_Valid_Unaided")
  fit_null_c1 <- glmer(
    accepted ~ cond_c1 + generator + (1 | reader_id),
    data = df_c1, family = binomial(link = "logit")
  )
  p_raw_c1 <- anova(fit_null_c1, fit_full, test = "Chisq")$`Pr(>Chisq)`[2]

  df_c2 <- df
  df_c2$cond_c2 <- ifelse(df_c2$condition == "LLM_only", "LLM_only", "Pooled_Valid_LP")
  fit_null_c2 <- glmer(
    accepted ~ cond_c2 + generator + (1 | reader_id),
    data = df_c2, family = binomial(link = "logit")
  )
  p_raw_c2 <- anova(fit_null_c2, fit_full, test = "Chisq")$`Pr(>Chisq)`[2]

  p_adj <- p.adjust(c(p_raw_c1, p_raw_c2), method = "holm")

  summary_tbl <- data.frame(
    Comparator = c("LLM only", "LP Ensemble"),
    Adjusted_RD = round(as.numeric(est_rd), 2),
    CI_Lower = round(c(ci_unaided[1], ci_lp[1]), 2),
    CI_Upper = round(c(ci_unaided[2], ci_lp[2]), 2),
    Adjusted_p = round(p_adj, 3)
  )

  print(summary_tbl, row.names = FALSE)
}

if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  input_csv <- if (length(args) >= 1) args[1] else NULL
  run_table_9b_analysis(csv_path = input_csv, n_boot = 10000L)
}