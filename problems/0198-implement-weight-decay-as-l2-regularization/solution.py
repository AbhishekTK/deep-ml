def apply_weight_decay(parameters: list[list[float]], gradients: list[list[float]], 
                       lr: float, weight_decay: float, apply_to_all: list[bool]) -> list[list[float]]:
    """
    Apply weight decay (L2 regularization) to parameters.
    
    Args:
        parameters: List of parameter arrays
        gradients: List of gradient arrays
        lr: Learning rate
        weight_decay: Weight decay factor
        apply_to_all: Boolean list indicating which parameter groups get weight decay
    
    Returns:
        Updated parameters
    """

    """
    # Your code here
    # pass
    gdt = lr*gradients
    wdt = weight_decay*lr*parameters
    parameters -=(gdt+wdt)
    return parameters
    """
    updated_parameters = []
    for param_group, grad_group ,should_decay in zip(parameters,gradients,apply_to_all):
        updated_group = []
        for p,g in zip(param_group,grad_group):
            decay_term = (weight_decay*p) if should_decay else 0.0
            p_new = p-lr*(g+decay_term)
            updated_group.append(p_new)
        updated_parameters.append(updated_group)
    return updated_parameters
        
















