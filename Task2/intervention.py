def curriculum(dev_rows, warm_updates):
    rows=[r for r in dev_rows if r['architecture']=='linear' and r['train_k']==16 and r['update']==4500 and r['test_k']==16 and r['mask']=='native']
    rows=list({(r['run'],r['regime']):r for r in rows}.values())
    if not rows:
        raise RuntimeError('Run the linear K16 baseline for all seeds before intervention')
    means={reg:sum(r['accuracy'] for r in rows if r['regime']==reg)/sum(r['regime']==reg for r in rows) for reg in ('near','far')}
    first=max(means,key=means.get)
    return dict(first_regime=first,warm_updates=warm_updates,development_accuracy=means,
                comparator='linear K16 mixed',prediction='Starting on the easier development regime will improve early associative binding and mixed/far generalization at equal state and parameter budget.',
                extra_state_bytes=0,parameter_change=0)


def train_regime(plan,step):
    return plan['first_regime'] if step<=plan['warm_updates'] else 'mixed'
