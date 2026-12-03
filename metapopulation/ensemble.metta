;; Each member carries its tree's vote weight. Ensemble weights belong to CTable patterns.
;; (: EnsembleMember (-> $a Type))
;; (: mkEnsembleMember (-> (Exemplar $a) Number (EnsembleMember $a)))
;; (: Ensemble (-> $a Type))
;; (: mkEnsemble (-> (List (EnsembleMember $a)) (List Number) Number (Ensemble $a)))
;; (: AdaBoostScorer (-> $a Type))
;; (: mkAdaBoostScorer (-> (CTable $a) (Ensemble $a) (AdaBoostScorer $a)))

;; Start with no members and one training weight of 1.0 per pattern.
;; Each pattern must represent one Boolean outcome of unit weight for the 0/-1 scorer.
;; Classic: ensemble.cc, ensemble constructor.
(= (createAdaBoostScorer (mkCTable $map $labels $totalWeight))
   (let $size (Map.length $map)
     (if (and (> $size 0)
              (all (map-atom (Map.items $map) ($pattern ($positive $negative))
                     (or (and (== $positive 1) (== $negative 0))
                         (and (== $positive 0) (== $negative 1))))))
         ;; The perfect-score tolerance is 2 * FLT_EPSILON * sqrt(pattern count).
         (mkAdaBoostScorer (mkCTable $map $labels $totalWeight)
           (mkEnsemble () (List.repeat $size 1.0) (* (* 2.0 (pow-math 2 -23)) (sqrt-math $size))))
         (Error AdaBoost "AdaBoost requires unique Boolean rows with unit weights"))))

;; Promote up to $limit candidates from one expansion. Classic: ensemble.cc, ensemble::add_adaboost.
;; Rank by stored raw score. Recompute the chosen candidate's error with the current row weights.
;; Later promotions use the same batch scores for ranking and the latest weights for error.
(= (addAdaBoost $ensemble () $limit) $ensemble)
(= (addAdaBoost (mkEnsemble $members $weights $tolerance) (cons $first $rest) $limit)
   (let* (
          ($best
           (foldl-atom $rest $first $current $candidate
             (if (> (getScore (getExemplarCscore $candidate))
                    (getScore (getExemplarCscore $current)))
                 $candidate
                 $current)))
          ($bscore (getExemplarBScore $best))
          ($error (getError $bscore $weights))
         )
     (if-error $error $error
       (if (not (and (<= 0.0 $error) (< $error 1.0)))
           (Error $error "AdaBoost error out of range")
           ;; A perfect tree replaces the ensemble. An error of at least 0.5 gives no positive vote.
           (if (< $error $tolerance)
               (mkEnsemble ((mkEnsembleMember $best 1.0)) (List.repeat (size-atom $weights) 1.0) $tolerance)
               (if (<= 0.5 $error)
                   (mkEnsemble $members $weights $tolerance)
                   (let* (
                          ($e 2.718281828459045)
                          ;; For a normalized error, correct rows contribute (1 - error) * exp(-alpha)
                          ;; to the exponential loss, and missed rows contribute error * exp(alpha).
                          ;; The minimum balances those terms, giving exp(2 * alpha) = (1 - error) / error.
                          ;; Taking the natural log and dividing by two gives the tree's vote weight.
                          ;; Classic uses this same formula with its fixed-divisor error. At error 1/4,
                          ;; alpha is ln(3)/2 and exp(alpha) is sqrt(3).
                          ($alpha (* 0.5 (log-math $e (/ (- 1.0 $error) $error))))
                          ($expAlpha (pow-math $e $alpha))
                          ($updatedWeights (updateAdaBoostWeights $weights $bscore $expAlpha))
                          ($tree (getExemplarTree $best))
                          ($updatedMembers
                           (if (any (map-atom $members (mkEnsembleMember $member $weight)
                                      (== (getExemplarTree $member) $tree)))
                               $members
                               (cons (mkEnsembleMember $best $alpha) $members)))
                          ($updatedEnsemble (mkEnsemble $updatedMembers $updatedWeights $tolerance))
                         )
                     (if-error $updatedWeights $updatedWeights
                       (if (<= $limit 1)
                           $updatedEnsemble
                           (addAdaBoost $updatedEnsemble
                             (filter-atom (cons $first $rest) $candidate (!= $candidate $best))
                             (- $limit 1)))))))))))

;; Inputs: One current weight and one 0/-1 loss per CTable pattern, plus exp(alpha).
;; Multiply a missed pattern by exp(alpha) and a correct pattern by exp(-alpha).
;; Classic's active bscore_base::update_weights branch leaves the resulting weights unnormalized.
(= (updateAdaBoostWeights $weights (mkBScore $scores) $expAlpha)
   (if (== (size-atom $scores) (size-atom $weights))
       (let $inverse (/ 1.0 $expAlpha)
         (map-atom (List.zip $weights $scores) ($weight $score)
           (* $weight (if (< -0.5 $score) $inverse $expAlpha))))
       (Error (mkBScore $scores) "Unexpected size of weight array!")))

;; Classic: ensemble::get_adaboost_tree. A single member is already a model.
;; In a combined tree, impulse maps True/False to 1/0. Each member contributes
;; alpha * (impulse - 0.5), so a zero total predicts False.
(= (getAdaBoostTree $members)
   (if (== (size-atom $members) 1)
       (let (mkEnsembleMember $candidate $weight) (car-atom $members)
         (getExemplarTree $candidate))
       (let $votes (map-atom $members (mkEnsembleMember $candidate $weight)
                     (mkTree (mkNode times)
                       ((mkTree (mkNode $weight) ())
                        (mkTree (mkNode plus)
                          ((mkTree (mkNode -0.5) ())
                           (mkTree (mkNode impulse) ((getExemplarTree $candidate))))))))
         (mkTree (mkNode greaterThanZero) ((mkTree (mkNode plus) $votes))))))

;; Return an exemplar for termination and output. Score the combined tree on
;; the original CTable without applying the current training weights.
(= (getAdaBoostModel (mkAdaBoostScorer $table (mkEnsemble $members $weights $tolerance)) $complexityRatio)
   (let* (
          ($tree (getAdaBoostTree $members))
          ($bscore (scoreTree $table $tree &bscoreCache))
         )
     (mkExemplar $tree (mkDemeId "ensemble")
       (getEnsembleCscore $members $bscore $complexityRatio) $bscore)))
