-- Gramis (Backup): When Gramis enters the field, you may search for 1
-- [Category (XII)] Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if ctx:may() then ctx:search_card_type("Forward", "XII") end
    end,
}
