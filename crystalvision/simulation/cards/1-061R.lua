-- Alexander (Summon): EX BURST Choose 1 Forward of cost 5 or more. Break it.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", min_cost = 5 })
        if target then target:destroy() end
    end,
}
