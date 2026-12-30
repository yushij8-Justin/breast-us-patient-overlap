# Second-language verification from aggregate tables only.
folder <- commandArgs(trailingOnly=TRUE)[1]
t <- function(name) read.csv(file.path(folder,paste0(name,'.csv')),stringsAsFactors=FALSE)
same <- function(a,b) stopifnot(max(abs(a-b))<=1e-10)
x <- t('contrasts')
z <- t('strata')
r <- t('stability')
v <- t('replicates')
stopifnot(nrow(x)==10L,nrow(z)==20L,nrow(r)==8L,nrow(v)==182L)
same(x$brier0-x$brier1,x$delta)
same(x$auc1-x$auc0,x$auc_diff)
same(x$d_positive+x$d_negative+x$d_zero,x$cases)
same((x$hi-x$lo)/2,x$half_width)
for(i in seq_len(nrow(x))) {
    u <- x[i,]
    g <- z[z$lib==u$lib & z$branch==u$branch,]
    stopifnot(nrow(g)==2L,sum(g$cases)==u$cases,all(g$cases==2*g$pairs))
    same(weighted.mean(g$delta,g$cases),u$delta)
    same(sqrt(sum(g$pairs*g$z_sd^2))/u$pairs,u$se)
}
for(i in seq_len(nrow(r))) {
    u <- r[i,]
    g <- v[v$lib==u$lib & v$kind==u$kind,]
    stopifnot(nrow(g)==u$valid_rounds,all(g$round==seq_len(nrow(g))))
    same(quantile(g$delta,probs=c(0,.25,.5,.75,1),type=7),unlist(u[c('min','q1','median','q3','max')]))
}
stopifnot(sum(t('fit_log')$fits)==124910L,all(t('controls')$max_zero_control<=1e-10))
cat("R audit PASS: paired means, Brier identities, AUC contrasts, analytic standard errors and repeat summaries.\n")
