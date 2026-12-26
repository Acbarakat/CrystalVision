-- Azul (4-098H): When Azul is put from the field into the Break Zone, choose 1
-- Lightning Monster of cost 3 or less in your Break Zone. You may play it onto
-- the field.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        -- "You may": choosing no card declines.
        local cards = ctx:select_cards({ kind = "Monster", element = "Lightning", max_cost = 3, up_to = true })
        if cards[1] then ctx:play_card(cards[1]) end
    end,
}
