return { on_enter = function(ctx)
    local target = ctx:choose_forward_filtered("all", nil, "dull")
    if target then target:destroy() end
end, on_ex_burst = function(ctx)
    local target = ctx:choose_forward_filtered("all", nil, "dull")
    if target then target:destroy() end
end }
