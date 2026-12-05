-- Geomancer: when it enters the field, choose 1 Forward; it gains Brave
-- until the end of the turn.
return {
    on_enter = function(ctx)
        local target = ctx:choose_forward()
        if target then target:grant_keyword("Brave") end
    end,
}
