-- Semblance of a Witch: When Semblance of a Witch enters the field, choose 1
-- Forward opponent controls. Freeze it.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:freeze() end
    end,
}
