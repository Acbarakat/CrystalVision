-- Lumina (13-085R): When Lumina enters the field, you may search for 1
-- [Category (XIII)] Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", category = "XIII" })
        if card then ctx:add_to_hand(card) end
    end,
}
