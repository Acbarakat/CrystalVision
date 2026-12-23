-- Masked Woman (3-076R): When Masked Woman enters the Field, choose 1 dull
-- Forward of cost 4 or less opponent controls. Break it.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent", dull = true, max_cost = 4 })
        if target then target:destroy() end
    end,
}
