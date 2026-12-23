-- Zidane (3-154S): If you control a [Category (IX)] Forward, the cost for
-- playing Zidane onto the field is reduced by 1.
-- When Zidane enters the field, select 1 of the following actions. "Draw 1
-- card." "Your opponent discards 1 card from his/her hand." "Activate all
-- [Category (IX)] Characters you control."
return {
    cost_reduction = {
        amount = 1,
        condition = { kind = "Forward", scope = "mine", category = "IX", min = 1 },
    },
    on_enter = function(ctx)
        local mode = ctx:choose_mode({
            "Draw 1 card.",
            "Your opponent discards 1 card from his/her hand.",
            "Activate all [Category (IX)] Characters you control.",
        })
        if mode == 1 then
            ctx:draw_cards("mine", 1)
        elseif mode == 2 then
            ctx:discard_from_hand("opponent", 1)
        else
            for _, character in ipairs(ctx:all_matching({ scope = "mine", category = "IX" })) do
                character:activate()
            end
        end
    end,
}
