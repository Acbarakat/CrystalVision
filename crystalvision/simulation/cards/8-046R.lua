-- Alexander (8-046R): Choose 1 Character of cost 4 or more. Break it.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Character", min_cost = 4 })
        if target then target:destroy() end
    end,
}
