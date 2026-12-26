-- Delita (4-087R): When Delita enters the field, choose 1 Forward opponent
-- controls. You may put 1 of your Forwards of the same cost other than Delita
-- into the Break Zone. If you do so, break the chosen Forward.
-- When Delita is chosen by Summons or abilities, Delita gains +1000 power
-- until the end of the turn.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if not target then return end
        -- "You may": choosing no Forward declines.
        local mine = ctx:select_target({
            kind = "Forward", scope = "mine", cost = { target:cost() }, exclude_self = true, up_to = true,
        })
        if not mine then return end
        mine:put_in_break_zone()
        target:destroy()
    end,
    on_chosen = function(ctx) ctx:source():gain_power(1000) end,
}
