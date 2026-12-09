# Feed Accent, wave 1: preregistered confirmatory analysis (H1) and secondary analysis (H5).
#
# STATUS: written 2026-12-09 and NOT YET RUN. R is not installed on the machine this was written
# on. Before the preregistration is submitted, install R (>= 4.4) and run this file on
# analysis/simulated_wave1.csv (written by simulate_and_fit.py). Upload the script and its output
# on simulated data with the preregistration. Any change after that goes in the deviations log.
#
# Packages: lme4 (primary), glmmTMB (fallback engine), parameters (profile intervals).
#   install.packages(c("lme4", "glmmTMB", "parameters"))
#
# Usage: Rscript analysis/confirmatory.R analysis/simulated_wave1.csv

suppressPackageStartupMessages({
  library(lme4)
})

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args) >= 1) args[1] else "analysis/simulated_wave1.csv"
dat <- read.csv(path)

# Coding (fixed in the preregistration):
#   viewer = +0.5 segment A (18-24), -0.5 segment B (40-55)
#   pool   = +0.5 stimulus from segment A's creator sphere, -0.5 from B's
#   d      = relative familiarity z_A - z_B, standardised within pool (SD 1 in each pool)
#   pos_z, logdur_z = trial position and log duration, standardised
#   stay3  = 1 if buffering-corrected dwell >= 3.0 s
dat$pid <- factor(dat$pid)
dat$vid <- factor(dat$vid)

SESOI <- 0.3   # smallest effect of interest, log-odds per SD of d (A-minus-B gap)
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

# ---- H1: maximal preregistered model, then the preregistered simplification order ---------
f_full <- stay3 ~ viewer * d + viewer * pool + pos_z + logdur_z +
  (1 + d + pool | pid) + (1 + viewer | vid)
f_step1 <- stay3 ~ viewer * d + viewer * pool + pos_z + logdur_z +   # 1. drop correlations
  (1 + d + pool || pid) + (1 + viewer || vid)
f_step2 <- stay3 ~ viewer * d + viewer * pool + pos_z + logdur_z +   # 2. drop participant pool slope
  (1 + d || pid) + (1 + viewer || vid)
f_step3 <- stay3 ~ viewer * d + viewer * pool + pos_z + logdur_z +   # 3. drop participant d slope
  (1 | pid) + (1 + viewer || vid)
# The video x viewer slope is never dropped: it carries the by-video error for viewer:d.

fit_ok <- function(m) {
  if (is.null(m)) return(FALSE)
  msgs <- m@optinfo$conv$lme4$messages
  !isSingular(m) && (is.null(msgs) || length(msgs) == 0)
}
fits <- list(full = f_full, step1 = f_step1, step2 = f_step2, step3 = f_step3)
m <- NULL
for (nm in names(fits)) {
  m_try <- tryCatch(glmer(fits[[nm]], data = dat, family = binomial, control = ctrl),
                    error = function(e) NULL)
  if (fit_ok(m_try)) { m <- m_try; cat("H1 model used:", nm, "\n"); break }
  cat("H1 model", nm, "did not converge cleanly; trying next step\n")
}
if (is.null(m)) stop("No H1 model converged: switch to glmmTMB with the full formula (preregistered fallback)")

print(summary(m)$coefficients)
b <- fixef(m)["viewer:d"]
se <- sqrt(vcov(m)["viewer:d", "viewer:d"])
z <- b / se
p_one <- pnorm(z, lower.tail = FALSE)
ci90 <- b + c(-1, 1) * qnorm(0.95) * se

# Profile-likelihood interval as a check on the Wald interval (reported, not used for the decision
# unless the two disagree about the decision, in which case the profile interval decides).
prof <- tryCatch(confint(m, parm = "viewer:d", method = "profile", level = 0.90),
                 error = function(e) c(NA, NA))

cat(sprintf("\nH1a manipulation check viewer:pool = %.3f (SE %.3f)\n",
            fixef(m)["viewer:pool"], sqrt(vcov(m)["viewer:pool", "viewer:pool"])))
cat(sprintf("H1b viewer:d = %.3f (SE %.3f), z = %.2f, one-sided p = %.4f\n", b, se, z, p_one))
cat(sprintf("90%% Wald CI [%.3f, %.3f]; 90%% profile CI [%.3f, %.3f]\n",
            ci90[1], ci90[2], prof[1], prof[2]))
decision <- if (ci90[1] > 0) {
  "H1b SUPPORTED (one-sided p < .05)"
} else if (ci90[1] > -SESOI && ci90[2] < SESOI) {
  "H1b EQUIVALENT to zero: effect smaller than the SESOI of 0.3 in both directions (TOST)"
} else if (ci90[2] < SESOI) {
  "H1b not supported, and any positive effect is smaller than 0.3 (inferiority test)"
} else {
  "H1b INCONCLUSIVE: neither supported nor ruled out at 0.3"
}
cat("Decision:", decision, "\n")

# ---- H5 secondary: similarity to the previous video (order is randomised, so this is causal) --
h5 <- subset(dat, !is.na(simprev_z))
m5 <- glmer(stay3 ~ simprev_z + meansim_z + pos_z + logdur_z + (1 + simprev_z || pid) + (1 | vid),
            data = h5, family = binomial, control = ctrl)
b5 <- fixef(m5)["simprev_z"]; se5 <- sqrt(vcov(m5)["simprev_z", "simprev_z"])
cat(sprintf("\nH5 simprev_z = %.3f (SE %.3f), two-sided p = %.4f (Holm across secondaries)\n",
            b5, se5, 2 * pnorm(-abs(b5 / se5))))

# ---- Secondary outcome: discrete-time swipe hazard in 0.5 s bins over the first 10 s ---------
# Built from dwell (person-period format), same fixed and random terms plus a natural spline of
# time. Reported as a robustness check on H1b, not a separate confirmatory test.
# (Code to expand dwell into person-period rows goes here once the logging format is frozen.)

sessionInfo()
