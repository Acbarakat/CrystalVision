-- Princess Goblin (12-008R): When Princess Goblin enters the field, you may
-- search for 1 Light Forward and add it to your hand.
-- When a Light Forward enters your field, put Princess Goblin into the Break
-- Zone.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", element = "Light" })
        if card then ctx:add_to_hand(card) end
    end,
    character_enter_filter = { kind = "Forward", element = "Light", scope = "mine" },
    on_character_enter = function(ctx) ctx:source():put_in_break_zone() end,
}
