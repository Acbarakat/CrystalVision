-- Arecia Al-Rashia (3-097R): When Arecia Al-Rashia enters the field, you
-- may search for 1 [Category (TYPE-0)] Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", category = "TYPE-0" })
        if card then ctx:add_to_hand(card) end
    end,
}
