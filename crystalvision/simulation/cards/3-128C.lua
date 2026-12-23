-- Dancer (3-128C): 《ダル》: Choose 1 Forward opponent controls. It loses all
-- abilities until the end of the turn.
return {
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
            if target then target:suppress_abilities() end
        end,
    },
}
