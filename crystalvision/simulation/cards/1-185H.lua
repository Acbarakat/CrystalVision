-- The Emperor: when put from the field into the Break Zone, search and play
-- another The Emperor onto the field dull.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        if ctx:may() then ctx:play_card_from_deck("The Emperor", true) end
    end,
}
