-- Odin: break a Forward costing 4 or less.
return { on_play = function(ctx)
    local target = ctx:choose_forward_filtered("all", 4)
    if target then target:destroy() end
end }
