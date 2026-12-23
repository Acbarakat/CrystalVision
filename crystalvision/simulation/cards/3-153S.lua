-- Ace (3-153S): When Ace enters the field, you may play 1 [Job (Class Zero
-- Cadet)] Forward from your hand onto the field.
-- When Ace is put from the field into the Break Zone, choose 1 [Job (Class
-- Zero Cadet)] Forward other than [Card Name (Ace)] from your Break Zone. Add
-- it to your hand.
return {
    on_enter = function(ctx)
        ctx:play_from_hand_spec({ kind = "Forward", job = "Class Zero Cadet", optional = true })
    end,
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        local cards = ctx:select_cards({
            zone = "break_zone", kind = "Forward", job = "Class Zero Cadet", exclude_name = "Ace",
        })
        if cards[1] then ctx:add_to_hand(cards[1]) end
    end,
}
