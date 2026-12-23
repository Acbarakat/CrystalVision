-- Porom (3-140R): When Porom enters the field, activate all the Forwards you
-- control.
-- Curaga 《S》: Choose 1 Forward you control. During this turn, the next
-- damage dealt to it becomes 0 instead.
return {
    on_enter = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine" })) do
            forward:activate()
        end
    end,
    activated = {
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", scope = "mine" })
            if target then target:prevent_next_damage() end
        end,
    },
}
