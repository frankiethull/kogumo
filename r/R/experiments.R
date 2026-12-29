# SPDX-License-Identifier: Apache-2.0
# Experiment-loop bookkeeping: locked split, log, leaderboard, report.
# Mirrors python/kogumo/experiments.py over the same on-disk schema
# (session.json + experiments.jsonl); a shared fixture proves both
# languages read the same log and agree on the best experiment and
# the leaderboard text. No JSON dependency: the writer and parser
# below cover the schema this file produces.

.kogumo_exp_schema <- 1L

`%||%` <- function(a, b) if (is.null(a)) b else a

# -- minimal JSON -----------------------------------------------------------

.kogumo_json_escape <- function(text) {
  text <- gsub("\\", "\\\\", text, fixed = TRUE)
  text <- gsub('"', '\\"', text, fixed = TRUE)
  text <- gsub("\n", "\\n", text, fixed = TRUE)
  text <- gsub("\r", "\\r", text, fixed = TRUE)
  text <- gsub("\t", "\\t", text, fixed = TRUE)
  paste0('"', text, '"')
}

.kogumo_json_write <- function(value) {
  if (is.null(value) || (length(value) == 1L && is.atomic(value) &&
                         isTRUE(is.na(value)))) {
    return("null")
  }
  if (is.list(value)) {
    nms <- names(value)
    if (!is.null(nms) && all(nzchar(nms))) {
      parts <- vapply(sort(nms), function(name) {
        paste0(.kogumo_json_escape(name), ": ",
               .kogumo_json_write(value[[name]]))
      }, character(1))
      return(paste0("{", paste(parts, collapse = ", "), "}"))
    }
    parts <- vapply(value, .kogumo_json_write, character(1))
    return(paste0("[", paste(parts, collapse = ", "), "]"))
  }
  if (length(value) != 1L) {
    parts <- vapply(as.list(value), .kogumo_json_write, character(1))
    return(paste0("[", paste(parts, collapse = ", "), "]"))
  }
  if (is.logical(value)) {
    return(if (value) "true" else "false")
  }
  if (is.numeric(value)) {
    if (!is.finite(value)) {
      stop("non-finite numbers cannot be recorded as JSON")
    }
    return(sprintf("%.15g", value))
  }
  .kogumo_json_escape(as.character(value))
}

.kogumo_json_parse <- function(text) {
  chars <- strsplit(text, "", fixed = TRUE)[[1]]
  pos <- new.env(parent = emptyenv())
  pos$i <- 1L
  peek <- function() {
    if (pos$i > length(chars)) "" else chars[pos$i]
  }
  skip_ws <- function() {
    while (pos$i <= length(chars) &&
           chars[pos$i] %in% c(" ", "\t", "\n", "\r")) {
      pos$i <- pos$i + 1L
    }
  }
  parse_string <- function() {
    pos$i <- pos$i + 1L  # opening quote
    out <- character(0)
    repeat {
      ch <- peek()
      if (!nzchar(ch)) stop("unterminated JSON string")
      if (ch == '"') {
        pos$i <- pos$i + 1L
        break
      }
      if (ch == "\\") {
        esc <- chars[pos$i + 1L]
        pos$i <- pos$i + 2L
        out <- c(out, switch(esc,
          "n" = "\n", "r" = "\r", "t" = "\t", "b" = "\b",
          "f" = "\f", "/" = "/", "\\" = "\\", '"' = '"',
          "u" = {
            hex <- paste(chars[pos$i:(pos$i + 3L)], collapse = "")
            pos$i <- pos$i + 4L
            intToUtf8(strtoi(hex, 16L))
          },
          stop("unsupported JSON escape: \\", esc)))
      } else {
        out <- c(out, ch)
        pos$i <- pos$i + 1L
      }
    }
    paste(out, collapse = "")
  }
  parse_value <- function() {
    skip_ws()
    ch <- peek()
    if (ch == "{") {
      pos$i <- pos$i + 1L
      out <- list()
      skip_ws()
      if (peek() == "}") {
        pos$i <- pos$i + 1L
        return(out)
      }
      repeat {
        skip_ws()
        key <- parse_string()
        skip_ws()
        if (peek() != ":") stop("expected ':' in JSON object")
        pos$i <- pos$i + 1L
        value <- parse_value()
        out[key] <- list(value)
        skip_ws()
        if (peek() == "}") {
          pos$i <- pos$i + 1L
          break
        }
        if (peek() != ",") stop("expected ',' in JSON object")
        pos$i <- pos$i + 1L
      }
      out
    } else if (ch == "[") {
      pos$i <- pos$i + 1L
      out <- list()
      skip_ws()
      if (peek() == "]") {
        pos$i <- pos$i + 1L
        return(out)
      }
      repeat {
        out[length(out) + 1L] <- list(parse_value())
        skip_ws()
        if (peek() == "]") {
          pos$i <- pos$i + 1L
          break
        }
        if (peek() != ",") stop("expected ',' in JSON array")
        pos$i <- pos$i + 1L
      }
      out
    } else if (ch == '"') {
      parse_string()
    } else {
      rest <- paste(chars[pos$i:length(chars)], collapse = "")
      if (startsWith(rest, "true")) {
        pos$i <- pos$i + 4L
        TRUE
      } else if (startsWith(rest, "false")) {
        pos$i <- pos$i + 5L
        FALSE
      } else if (startsWith(rest, "null")) {
        pos$i <- pos$i + 4L
        NULL
      } else {
        match <- regmatches(
          rest, regexpr("^-?[0-9]+(\\.[0-9]+)?([eE][-+]?[0-9]+)?",
                        rest))
        if (!nzchar(match)) stop("invalid JSON value at: ",
                                 substr(rest, 1, 20))
        pos$i <- pos$i + nchar(match)
        as.numeric(match)
      }
    }
  }
  value <- parse_value()
  skip_ws()
  value
}

# -- session files ----------------------------------------------------------

.kogumo_exp_dir <- function(session) {
  if (inherits(session, "kogumo_experiment_session")) {
    session$dir
  } else {
    as.character(session)
  }
}

.kogumo_exp_read_session <- function(dir) {
  path <- file.path(dir, "session.json")
  if (!file.exists(path)) {
    stop("no experiment session at ", dir, " (missing session.json); ",
         "start one with kogumo_experiment_session()")
  }
  session <- .kogumo_json_parse(
    paste(readLines(path, warn = FALSE), collapse = "\n"))
  if (!isTRUE(session$schema_version == .kogumo_exp_schema)) {
    stop("unsupported session schema_version ",
         session$schema_version, " in ", path)
  }
  session
}

.kogumo_exp_read_records <- function(dir) {
  path <- file.path(dir, "experiments.jsonl")
  if (!file.exists(path)) {
    return(list())
  }
  lines <- readLines(path, warn = FALSE)
  lines <- lines[nzchar(trimws(lines))]
  lapply(lines, .kogumo_json_parse)
}

.kogumo_exp_write_session <- function(dir, session) {
  # steering and other arrays must stay arrays even at length 0/1.
  if (!is.null(session$steering) && !is.list(session$steering)) {
    session$steering <- as.list(session$steering)
  }
  writeLines(.kogumo_json_write(session),
             file.path(dir, "session.json"))
}

#' Fingerprint a locked split from its validation row ids
#'
#' The canonical form is the ids as strings joined by newlines with
#' a trailing newline, hashed with MD5. The Python mirror
#' (`split_fingerprint()`) produces the identical digest, so a
#' session started in one language accepts records from the other.
#' This is an identity check, not a security mechanism.
#'
#' @param row_ids Validation row ids.
#' @return MD5 hex digest as a string.
#' @export
kogumo_split_fingerprint <- function(row_ids) {
  ids <- as.character(row_ids)
  if (length(ids) == 0L) {
    stop("row_ids must be non-empty")
  }
  tmp <- tempfile()
  on.exit(unlink(tmp), add = TRUE)
  writeBin(charToRaw(paste0(paste(ids, collapse = "\n"), "\n")), tmp)
  unname(tools::md5sum(tmp))
}

#' Start an experiment session and lock its split
#'
#' Creates a session directory holding `session.json` (task, primary
#' metric, direction, split fingerprint, optional budget and
#' steering notes) and an empty `experiments.jsonl` log. The split
#' is locked before the first experiment runs; records scored on
#' different validation rows are refused by
#' [kogumo_record_experiment()]. Mirrors Python
#' `start_experiment_session()` over the same on-disk schema.
#'
#' @param dir Session directory, created if needed.
#' @param task `"regression"` or `"classification"`.
#' @param metric Name of the primary selection metric, for example
#'   `"rmse"` or `"log_loss"`.
#' @param direction `"lower"` or `"higher"`: whether lower or higher
#'   scores are better.
#' @param validation_ids Row ids of the locked validation split,
#'   fingerprinted with [kogumo_split_fingerprint()]. Exactly one of
#'   `validation_ids` and `fingerprint` is required.
#' @param fingerprint A precomputed split fingerprint, for example
#'   from Python.
#' @param max_experiments Optional budget; recording beyond it is
#'   refused, and failed experiments count against it.
#' @param steering Character vector of user facts and directions
#'   recorded with the session.
#' @param overwrite Replace an existing session in `dir`, discarding
#'   its log.
#' @return Object of class `kogumo_experiment_session`.
#' @export
kogumo_experiment_session <- function(dir, task, metric,
                                      direction = "lower",
                                      validation_ids = NULL,
                                      fingerprint = NULL,
                                      max_experiments = NULL,
                                      steering = NULL,
                                      overwrite = FALSE) {
  task <- match.arg(task, c("regression", "classification"))
  direction <- match.arg(direction, c("lower", "higher"))
  if (!is.character(metric) || length(metric) != 1L ||
      !nzchar(metric)) {
    stop("metric must be a non-empty string")
  }
  if (is.null(validation_ids) == is.null(fingerprint)) {
    stop("pass exactly one of validation_ids and fingerprint")
  }
  n_validation <- NULL
  if (!is.null(validation_ids)) {
    fingerprint <- kogumo_split_fingerprint(validation_ids)
    n_validation <- length(validation_ids)
  }
  if (!is.null(max_experiments) &&
      (length(max_experiments) != 1L || max_experiments < 1)) {
    stop("max_experiments must be a positive number")
  }
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  if (file.exists(file.path(dir, "session.json")) && !overwrite) {
    stop("experiment session already exists at ", dir,
         "; pass overwrite = TRUE to discard it and start over")
  }
  session <- list(
    schema_version = .kogumo_exp_schema,
    task = task,
    metric = metric,
    direction = direction,
    split_fingerprint = fingerprint,
    n_validation = n_validation,
    max_experiments = max_experiments,
    steering = as.list(steering %||% character(0)),
    created_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ",
                         tz = "UTC")
  )
  .kogumo_exp_write_session(dir, session)
  writeLines(character(0), file.path(dir, "experiments.jsonl"))
  structure(list(dir = dir), class = "kogumo_experiment_session")
}

#' @export
print.kogumo_experiment_session <- function(x, ...) {
  session <- .kogumo_exp_read_session(x$dir)
  cat(sprintf(
    "kogumo experiment session at %s (%s, %s, %s is better)\n",
    x$dir, session$task, session$metric, session$direction))
  invisible(x)
}

#' Record one experiment in a session log
#'
#' `score` is the primary metric on the locked validation rows and
#' is required for `status = "success"`, as is `fingerprint` (pass
#' `kogumo_split_fingerprint(validation_ids)` for the rows the
#' score was computed on); a missing or differing fingerprint is
#' refused, so a successful record is always verified against the
#' locked split. Failed experiments record no score, may omit
#' `fingerprint`, and are then written with
#' `split_fingerprint = NULL` and `fingerprint_verified = FALSE`
#' instead of being stamped with the locked fingerprint. Duplicate
#' names and records beyond the session budget are refused.
#' Mirrors Python `record_experiment()`.
#'
#' @param session A `kogumo_experiment_session` or session directory.
#' @param name Unique experiment name.
#' @param kind Experiment kind, for example `"baseline"`, `"tier"`,
#'   `"features"`, `"boost"`, `"ensemble"`, or `"conformal"`.
#' @param score Primary metric on the locked validation rows.
#' @param metrics Named list of secondary metrics.
#' @param config Named list describing the setup (tier, context,
#'   seed, and so on).
#' @param status `"success"` or `"failed"`.
#' @param seconds Wall-clock seconds the experiment took.
#' @param note Free-text note; for failures, what went wrong.
#' @param fingerprint Split fingerprint the experiment was scored
#'   on. Required for `status = "success"`; checked against the
#'   locked split whenever supplied.
#' @return The record as written, invisibly.
#' @export
kogumo_record_experiment <- function(session, name, kind,
                                     score = NULL, metrics = list(),
                                     config = list(),
                                     status = "success",
                                     seconds = NULL, note = "",
                                     fingerprint = NULL) {
  dir <- .kogumo_exp_dir(session)
  locked <- .kogumo_exp_read_session(dir)
  status <- match.arg(status, c("success", "failed"))
  if (!is.character(name) || length(name) != 1L || !nzchar(name)) {
    stop("name must be a non-empty string")
  }
  if (!is.character(kind) || length(kind) != 1L || !nzchar(kind)) {
    stop("kind must be a non-empty string")
  }
  if (!is.null(fingerprint) &&
      fingerprint != locked$split_fingerprint) {
    stop("split fingerprint mismatch: this experiment was scored ",
         "on different validation rows than the session locked (",
         fingerprint, " != ", locked$split_fingerprint,
         "); refusing to record it on this leaderboard")
  }
  if (status == "success") {
    if (is.null(score) || length(score) != 1L ||
        !is.finite(score)) {
      stop("a successful experiment needs a finite score")
    }
    if (is.null(fingerprint)) {
      stop("a successful experiment needs fingerprint = ",
           "kogumo_split_fingerprint(validation_ids) for the ",
           "rows it was scored on; refusing to record an ",
           "unverified score on this leaderboard")
    }
  } else if (!is.null(score)) {
    stop("a failed experiment records no score")
  }
  if (!is.null(seconds) &&
      (length(seconds) != 1L || !is.finite(seconds) ||
       seconds < 0)) {
    stop("seconds must be a non-negative number")
  }
  records <- .kogumo_exp_read_records(dir)
  if (any(vapply(records, function(r) identical(r$name, name),
                 logical(1)))) {
    stop("experiment '", name, "' is already recorded; names are ",
         "unique so the leaderboard stays unambiguous")
  }
  budget <- locked$max_experiments
  if (!is.null(budget) && length(records) >= budget) {
    stop("experiment budget exhausted (", budget, " recorded); ",
         "raise max_experiments deliberately or stop and report")
  }
  record <- list(
    name = name,
    kind = kind,
    status = status,
    score = score,
    metrics = metrics,
    config = config,
    seconds = seconds,
    note = as.character(note),
    split_fingerprint = fingerprint,
    fingerprint_verified = !is.null(fingerprint)
  )
  cat(.kogumo_json_write(record), "\n",
      file = file.path(dir, "experiments.jsonl"), append = TRUE)
  invisible(record)
}

#' Record a user fact or direction on an experiment session
#'
#' @param session A `kogumo_experiment_session` or session directory.
#' @param note The steering note.
#' @return The session's steering notes, invisibly.
#' @export
kogumo_add_steering <- function(session, note) {
  dir <- .kogumo_exp_dir(session)
  locked <- .kogumo_exp_read_session(dir)
  steering <- locked$steering %||% list()
  if (!is.list(steering)) steering <- as.list(steering)
  steering[[length(steering) + 1L]] <- as.character(note)
  locked$steering <- steering
  .kogumo_exp_write_session(dir, locked)
  invisible(steering)
}

.kogumo_exp_ranked <- function(session, records) {
  scored <- Filter(
    function(r) identical(r$status, "success") && !is.null(r$score),
    records)
  if (length(scored) == 0L) {
    return(list())
  }
  scores <- vapply(scored, function(r) r$score, numeric(1))
  scored[order(scores,
               decreasing = identical(session$direction, "higher"))]
}

#' Best experiment in a session
#'
#' @param session A `kogumo_experiment_session` or session directory.
#' @return The best successful record as a list, or `NULL`.
#' @export
kogumo_best_experiment <- function(session) {
  dir <- .kogumo_exp_dir(session)
  ranked <- .kogumo_exp_ranked(.kogumo_exp_read_session(dir),
                               .kogumo_exp_read_records(dir))
  if (length(ranked) == 0L) NULL else ranked[[1]]
}

#' Experiment leaderboard as markdown
#'
#' Best first, failures kept. The text is byte-identical to the
#' Python mirror's `experiment_leaderboard()` for the same log.
#'
#' @param session A `kogumo_experiment_session` or session directory.
#' @return Leaderboard markdown as a single string.
#' @export
kogumo_experiment_leaderboard <- function(session) {
  dir <- .kogumo_exp_dir(session)
  locked <- .kogumo_exp_read_session(dir)
  records <- .kogumo_exp_read_records(dir)
  ranked <- .kogumo_exp_ranked(locked, records)
  ranked_names <- vapply(ranked, function(r) r$name, character(1))
  failed <- Filter(function(r) !(r$name %in% ranked_names), records)
  direction <- if (identical(locked$direction, "lower")) {
    "lower is better"
  } else {
    "higher is better"
  }
  lines <- c(
    sprintf("# Leaderboard (%d successful, %d failed)",
            length(ranked), length(failed)),
    sprintf("Task: %s; metric: %s (%s); split: %s",
            locked$task, locked$metric, direction,
            locked$split_fingerprint),
    "",
    "| rank | experiment | kind | score | seconds | |",
    "|---|---|---|---|---|---|"
  )
  fmt_seconds <- function(record) {
    if (is.null(record$seconds)) "" else sprintf("%.1f",
                                                  record$seconds)
  }
  if (length(ranked) > 0L) {
    best_score <- ranked[[1]]$score
    for (rank in seq_along(ranked)) {
      record <- ranked[[rank]]
      lines <- c(lines, sprintf(
        "| %d | %s | %s | %.6f | %s | %s |",
        rank, record$name, record$kind, record$score,
        fmt_seconds(record),
        if (rank == 1L) {
          "best"
        } else if (record$score == best_score) {
          "tied"
        } else {
          ""
        }))
    }
  }
  for (record in failed) {
    note <- if (!is.null(record$note) && nzchar(record$note)) {
      strsplit(record$note, "\n", fixed = TRUE)[[1]][1]
    } else {
      record$status
    }
    lines <- c(lines, sprintf(
      "| - | %s | %s | - | %s | %s |",
      record$name, record$kind, fmt_seconds(record),
      substr(note, 1, 60)))
  }
  paste0(paste(lines, collapse = "\n"), "\n")
}

#' Write the experiment report files and return the facts
#'
#' Writes `leaderboard.md` and `report_facts.json` into the session
#' directory. Every number a report shows comes from the returned
#' facts, computed from the log; prose around them is the author's.
#' Mirrors Python `write_experiment_report()`.
#'
#' @param session A `kogumo_experiment_session` or session directory.
#' @return The report facts as a list.
#' @export
kogumo_experiment_report <- function(session) {
  dir <- .kogumo_exp_dir(session)
  locked <- .kogumo_exp_read_session(dir)
  records <- .kogumo_exp_read_records(dir)
  ranked <- .kogumo_exp_ranked(locked, records)
  ranked_names <- vapply(ranked, function(r) r$name, character(1))
  failed <- Filter(function(r) !(r$name %in% ranked_names), records)
  best <- if (length(ranked) == 0L) NULL else ranked[[1]]
  baselines <- Filter(
    function(r) identical(r$kind, "baseline"), ranked)
  baseline <- if (length(baselines) == 0L) NULL else baselines[[1]]
  improvement <- NULL
  if (!is.null(best) && !is.null(baseline)) {
    improvement <- if (identical(locked$direction, "lower")) {
      baseline$score - best$score
    } else {
      best$score - baseline$score
    }
  }
  # Lane kinds mirror Python: baseline is the reference, internal
  # kinds are kogumo setups, external challengers are "external".
  internal_kinds <- c("tier", "features", "boost", "ensemble",
                      "conformal", "calibration")
  internal <- Filter(function(r) r$kind %in% internal_kinds, ranked)
  external <- Filter(
    function(r) identical(r$kind, "external"), ranked)
  best_internal <- if (length(internal) == 0L) NULL else internal[[1]]
  best_external <- if (length(external) == 0L) NULL else external[[1]]
  improvement_external <- NULL
  if (!is.null(best_internal) && !is.null(best_external)) {
    improvement_external <- if (identical(locked$direction, "lower")) {
      best_internal$score - best_external$score
    } else {
      best_external$score - best_internal$score
    }
  }
  facts <- list(
    schema_version = .kogumo_exp_schema,
    task = locked$task,
    metric = locked$metric,
    direction = locked$direction,
    split_fingerprint = locked$split_fingerprint,
    n_validation = locked$n_validation,
    n_experiments = length(records),
    n_success = length(ranked),
    n_failed = length(records) - length(ranked),
    # Records written before fingerprint verification was
    # mandatory have no fingerprint_verified field; they count as
    # unverified, as do failed records recorded without one.
    n_unverified_fingerprint = sum(vapply(
      records, function(r) !isTRUE(r$fingerprint_verified),
      logical(1))),
    max_experiments = locked$max_experiments,
    steering = locked$steering %||% list(),
    baseline = baseline,
    best = best,
    improvement_vs_baseline = improvement,
    best_internal = best_internal,
    best_external = best_external,
    improvement_external_vs_internal = improvement_external,
    leaderboard = lapply(seq_along(ranked), function(rank) {
      record <- ranked[[rank]]
      list(rank = rank, name = record$name, kind = record$kind,
           score = record$score, seconds = record$seconds)
    }),
    failed = lapply(failed, function(record) {
      list(name = record$name, kind = record$kind,
           note = record$note %||% "")
    })
  )
  writeLines(kogumo_experiment_leaderboard(dir),
             file.path(dir, "leaderboard.md"), sep = "")
  writeLines(.kogumo_json_write(facts),
             file.path(dir, "report_facts.json"))
  facts
}
